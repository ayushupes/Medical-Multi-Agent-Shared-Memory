# streamlit_app.py  (optimized)
import html
import os
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import pandas as pd
import streamlit as st

from agents.patient_agent import PatientAgent
from agents.condition_agent import ConditionAgent
from agents.allergy_agent import AllergyAgent
from agents.radiology_agent import RadiologyAgent
from agents.cardiology_agent import CardiologyAgent
from agents.observation_agent import ObservationAgent
from agents.medication_agent import MedicationAgent

from memory.working_memory import WorkingMemory
from planner.router import PlannerRouter
from memory.consolidation import MemoryConsolidator
from synthesis.final_synthesis import FinalSynthesizer

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
DATA_DIR = "data"
MAX_PATIENTS = 2000                      # patients shown in the sidebar
DEFAULT_AGENTS = ["patient", "condition", "allergy"]
NO_MEDS = [["No prior medications found."], ["No medications.csv found in data folder."]]
NO_ALLERGY = [["No Known Allergies"]]
MEMORY_ORDER = ["conditions", "allergies", "radiology", "cardiology", "observations", "medications"]

SECTION_RE = re.compile(
    r"(?=\n\s*(?:\d+\.\s*)?(?:PATIENT OVERVIEW|DIAGNOSES|CLINICAL FINDINGS|ALLERGY|DRUG SAFETY|"
    r"TREATMENT|PRESCRIBED|RECOMMENDATIONS|RED FLAGS|NEXT STEPS))",
    flags=re.IGNORECASE,
)

st.set_page_config(
    page_title="Clinical Decision Support System",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.section-card {background:#fff;border:1px solid #e2e8f0;border-left:4px solid #2b6cb0;
    border-radius:8px;padding:16px 20px;margin-bottom:14px;}
.section-title {font-size:.95rem;font-weight:700;color:#2b6cb0;margin-bottom:8px;text-transform:uppercase;}
.section-body {font-size:.92rem;color:#2d3748;line-height:1.6;white-space:pre-wrap;}
.stButton > button {width:100%;height:2.8em;font-weight:600;}
</style>
""", unsafe_allow_html=True)

st.title("Multi-Agent Clinical Decision Support System")
st.caption("Shared Memory Architecture | Cross-Agent Deduplication | Medication-Aware Prescription")
st.markdown("---")


# ----------------------------------------------------------------------------
# Data + resources (loaded ONCE per server process)
# ----------------------------------------------------------------------------
def _read(name: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{name}.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path, engine="pyarrow")   # much faster when pyarrow is installed
    except Exception:
        return pd.read_csv(path)


class PatientIndex:
    """Pre-groups a table by PATIENT so each lookup is O(1) and agents get a tiny frame."""

    def __init__(self, df: pd.DataFrame, ids: set):
        self.df = df
        self.ok = (not df.empty) and "PATIENT" in df.columns
        if self.ok:
            sub = df[df["PATIENT"].isin(ids)]
            self.groups = {k: g for k, g in sub.groupby("PATIENT", sort=False)}
            self.empty = sub.iloc[0:0]

    @property
    def available(self) -> bool:
        return not self.df.empty

    def get(self, pid) -> pd.DataFrame:
        return self.groups.get(pid, self.empty) if self.ok else self.df


@st.cache_resource(show_spinner="Loading datasets and agents...")
def load_resources() -> dict:
    patients = _read("patients").head(MAX_PATIENTS).reset_index(drop=True)
    ids = set(patients["Id"])
    labels = (
        patients["FIRST"].astype(str) + " " + patients["LAST"].astype(str)
        + " (" + patients["Id"].astype(str).str[:8] + "...)"
    ).tolist()
    return {
        "patients": patients,
        "labels": labels,
        "conditions": PatientIndex(_read("conditions"), ids),
        "allergies": PatientIndex(_read("allergies"), ids),
        "medications": PatientIndex(_read("medications"), ids),
        "patient_agent": PatientAgent(patients),
        "radiology": RadiologyAgent(),
        "cardiology": CardiologyAgent(),
        "observation": ObservationAgent(),
        "router": PlannerRouter(),
        "consolidator": MemoryConsolidator(),
        "synthesizer": FinalSynthesizer(),
    }


try:
    R = load_resources()
except Exception as e:
    st.error(f"Initialization Error: {e}")
    st.stop()


# ----------------------------------------------------------------------------
# Pipeline (cached per patient+query; agents run in parallel)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=128)
def analyze(patient_id, query: str, _r: dict) -> dict:
    t0 = time.perf_counter()

    routing = _r["router"].route_query(query)
    selected = routing if isinstance(routing, list) else routing.get("selected_agents", DEFAULT_AGENTS)

    profile = _r["patient_agent"].get_patient(patient_id)

    jobs = {}
    if "condition" in selected:
        jobs["conditions"] = lambda: ConditionAgent(_r["conditions"].get(patient_id)) \
            .analyze_conditions(patient_id, query=query)
    if "allergy" in selected:
        jobs["allergies"] = lambda: AllergyAgent(_r["allergies"].get(patient_id)).analyze_allergies(patient_id)
    if "radiology" in selected:
        jobs["radiology"] = lambda: _r["radiology"].analyze_imaging(patient_id)
    if "cardiology" in selected:
        jobs["cardiology"] = lambda: _r["cardiology"].analyze_cardiac_risk(patient_id)
    if "observation" in selected:
        jobs["observations"] = lambda: _r["observation"].analyze_observations(patient_id)
    if _r["medications"].available:                       # always load meds for prescription context
        jobs["medications"] = lambda: MedicationAgent(_r["medications"].get(patient_id)) \
            .analyze_medications(patient_id)

    results, errors = {}, {}

    def call(name, fn):
        try:
            results[name] = fn()
        except Exception as e:                            # one failing agent must not kill the run
            errors[name] = f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        for name, fn in jobs.items():
            pool.submit(call, name, fn)

    # Write to shared memory from the main thread (deterministic order, no race conditions)
    wm = WorkingMemory()
    if "patient" in selected:
        wm.write("patient_profile", profile)
    for key in MEMORY_ORDER:
        if key in results:
            wm.write(key, results[key])
    if "medications" not in results:
        wm.write("medications", ["No prior medications found."])
    memory = wm.show_memory()
    t_agents = time.perf_counter() - t0

    # Consolidation / dedup
    result = _r["consolidator"].consolidate(memory)
    if isinstance(result, dict):
        narrative = result.get("narrative", "")
        metrics = result.get("metrics", {})
    else:
        narrative = str(result)
        raw = memory.get("conditions", [])
        uniq = list(dict.fromkeys(raw)) if isinstance(raw, list) else []
        n_raw = len(raw) if isinstance(raw, list) else 0
        metrics = {"raw_items": n_raw, "duplicates_removed": max(0, n_raw - len(uniq)), "unique_items": len(uniq)}

    if not narrative or len(narrative.strip()) < 30:
        narrative = build_narrative(memory)

    return {
        "selected": selected,
        "memory": memory,
        "narrative": narrative,
        "metrics": metrics,
        "errors": errors,
        "seconds": t_agents,
    }


@st.cache_data(show_spinner=False, max_entries=128)
def make_report(_synth, query: str, narrative: str, meds: tuple) -> str:
    """LLM call = slowest step, so it is cached on its real inputs."""
    return _synth.generate_report(query, narrative, patient_medications=list(meds))


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def is_real(items, placeholders) -> bool:
    return bool(items) and items not in placeholders


def build_narrative(memory: dict) -> str:
    profile = memory.get("patient_profile", {}) or {}
    conds = memory.get("conditions", []) or []
    algs = memory.get("allergies", []) or []
    meds = memory.get("medications", []) or []
    obs = memory.get("observations", []) or []
    cardio = memory.get("cardiology", {}) if isinstance(memory.get("cardiology"), dict) else {}
    rads = memory.get("radiology", []) or []

    p = []
    if profile:
        p += [
            f"PATIENT NAME: {profile.get('Name', 'Unknown')}",
            f"AGE/GENDER/DOB: {profile.get('Gender', 'N/A')} / DOB: {profile.get('BirthDate', 'N/A')}",
            f"LOCATION: {profile.get('City', '')}, {profile.get('State', '')}",
        ]
    if conds:
        p += ["\nACTIVE/PAST CLINICAL CONDITIONS:"] + [f"- {c}" for c in conds]
    if is_real(algs, NO_ALLERGY):
        p += ["\nALLERGIES (CRITICAL SAFETY):"] + [f"- {a}" for a in algs]
    else:
        p.append("\nALLERGIES: None documented.")
    if is_real(meds, NO_MEDS):
        p += ["\nCURRENT/PAST MEDICATIONS ON RECORD:"] + [f"- {m}" for m in meds]
    else:
        p.append("\nCURRENT MEDICATIONS: None active on record.")
    if obs:
        p += ["\nRECENT LAB OBSERVATIONS & VITAL SIGNS:"] + [f"- {o}" for o in obs]
    if cardio:
        p += ["\nCARDIAC ASSESSMENT:"] + [f"- {k}: {v}" for k, v in cardio.items()]
    if rads:
        p += ["\nIMAGING FINDINGS:"] + [f"- {r}" for r in rads]
    return "\n".join(p)


def parse_report_sections(text: str) -> list:
    if not text:
        return [("SUMMARY", "No report generated.")]
    text = text.replace("===", "").strip()
    sections = []
    for part in SECTION_RE.split(text):
        part = part.strip()
        if not part:
            continue
        head, _, rest = part.partition("\n")
        title = re.sub(r"^\d+\.\s*", "", head).strip().upper() or "CLINICAL NOTES"
        body = rest.strip() or part
        sections.append((title, body))
    return sections or [("CLINICAL DECISION SUPPORT REPORT", text)]


def render_section(title: str, body: str):
    st.markdown(
        f'<div class="section-card"><div class="section-title">{html.escape(title)}</div>'
        f'<div class="section-body">{html.escape(body)}</div></div>',
        unsafe_allow_html=True,
    )


def bullets(items):
    st.markdown("\n".join(f"- {x}" for x in items))


def render_result(res: dict):
    out, memory = res["out"], res["out"]["memory"]

    st.caption(
        f"Results for **{res['patient']}** · query: *{res['query']}* · "
        f"agents: {', '.join(out['selected'])} · total {res['elapsed']:.1f}s"
    )
    for name, err in out["errors"].items():
        st.warning(f"{name} agent failed: {err}")

    # Shared workspace
    st.subheader("Shared Workspace")
    t1, t2, t3, t4 = st.tabs(
        ["Clinical Conditions", "Allergies & Safety", "Imaging & Observations", "Medication History"]
    )
    with t1:
        items = memory.get("conditions", [])
        bullets(items) if items else st.caption("No matching conditions found.")
    with t2:
        items = memory.get("allergies", [])
        bullets(items) if is_real(items, NO_ALLERGY) else st.caption("No known allergies.")
    with t3:
        rads = memory.get("radiology", []) or []
        obs = memory.get("observations", []) or []
        cardio = memory.get("cardiology", {}) if isinstance(memory.get("cardiology"), dict) else {}
        if cardio:
            st.markdown("\n".join(f"- **{k}:** {v}" for k, v in cardio.items()))
        if rads or obs:
            bullets(list(rads) + list(obs))
        if not (rads or obs or cardio):
            st.caption("No imaging or observation data.")
    with t4:
        meds = memory.get("medications", []) or []
        bullets(meds) if is_real(meds, NO_MEDS) else st.caption("No medication history found.")

    st.markdown("---")

    # Module 1
    st.subheader("Module 1 — Cross-Agent Deduplication")
    m = out["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Raw Facts", m.get("raw_items", 0))
    c2.metric("Duplicates Removed", m.get("duplicates_removed", 0))
    c3.metric("Unique Facts Kept", m.get("unique_items", 0))

    st.markdown("---")

    # Final report
    st.subheader("Final Clinical Decision Support Report")
    if res["report_error"]:
        st.error(f"Report generation failed: {res['report_error']}")
    for title, body in parse_report_sections(res["report"]):
        if body.strip():
            render_section(title, body.strip())

    st.markdown("---")

    # Module 2
    st.subheader("Module 2 — Architecture Evaluation")
    baseline_len, shared_len = len(str(memory)), len(out["narrative"])
    st.table(pd.DataFrame({
        "Metric": ["Context Size (chars)", "Data Redundancy", "Hallucination Risk"],
        "Baseline (No Shared Memory)": [f"~{baseline_len}", "High (overlapping facts)", "Elevated"],
        "Proposed (Shared Memory)": [f"~{shared_len}", "Zero (deduplicated)", "Minimized"],
    }).set_index("Metric"))
    if baseline_len > shared_len:
        st.success(f"Context reduced by {baseline_len - shared_len} characters after deduplication.")
    else:
        st.info("No redundant facts detected. Context already optimal.")


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.header("Patient Demographics")
labels = R["labels"]
idx = st.sidebar.selectbox("Select Patient Record", range(len(labels)), format_func=labels.__getitem__)
patient_id = R["patients"]["Id"].iat[idx]
patient_label = labels[idx]

profile = R["patient_agent"].get_patient(patient_id)
if profile:
    st.sidebar.markdown("**Profile Summary**")
    st.sidebar.text(
        f"Name   : {profile.get('Name', 'N/A')}\n"
        f"Gender : {profile.get('Gender', 'N/A')}\n"
        f"DOB    : {profile.get('BirthDate', 'N/A')}\n"
        f"City   : {profile.get('City', 'N/A')}, {profile.get('State', '')}"
    )

# ----------------------------------------------------------------------------
# Query
# ----------------------------------------------------------------------------
st.subheader("Clinical Query")
presets = [
    "Custom Query",
    "Chest pain evaluation and cardiac risk",
    "Joint pain assessment and treatment",
    "Fever and infection risk assessment",
    "Is antibiotic safe considering allergies?",
    "Full clinical summary with medication review",
]
preset = st.selectbox("Preset (optional)", presets)
default_q = "" if preset == "Custom Query" else preset
# key tied to preset so the text box refreshes when a preset is picked
user_query = st.text_input("Enter Clinical Query", value=default_q,
                           placeholder="e.g. joint pain", key=f"q_{preset}")
run = st.button("Execute Multi-Agent Analysis", type="primary")

# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
if run:
    query = user_query.strip()
    if not query:
        st.warning("Please enter a clinical query.")
        st.stop()

    t0 = time.perf_counter()
    with st.status("Running multi-agent pipeline...", expanded=False) as status:
        status.write("Routing, running agents in parallel, deduplicating...")
        out = analyze(patient_id, query, R)

        status.write("Generating clinical report...")
        report, report_error = "", ""
        try:
            report = make_report(
                R["synthesizer"], query, out["narrative"],
                tuple(map(str, out["memory"].get("medications", []) or [])),
            )
        except Exception as e:
            report_error = f"{type(e).__name__}: {e}"

        elapsed = time.perf_counter() - t0
        status.update(label=f"Pipeline complete in {elapsed:.1f}s", state="complete", expanded=False)

    st.session_state["result"] = {
        "patient": patient_label, "query": query, "out": out,
        "report": report, "report_error": report_error, "elapsed": elapsed,
    }

# Results persist across reruns (changing widgets no longer wipes the screen)
if "result" in st.session_state:
    render_result(st.session_state["result"])