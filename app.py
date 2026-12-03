# app.py  (optimized)
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import pandas as pd

from src.data_loader import DataLoader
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
from evaluation.evaluator import SystemEvaluator

LINE = "-" * 70
DEFAULT_AGENTS = ["patient", "condition", "allergy"]
NO_MEDS = [["No medications.csv found in data folder."], ["No prior medications found."]]
MEMORY_ORDER = ["conditions", "allergies", "radiology", "cardiology", "observations", "medications"]
MED_PATH = "data/medications.csv"


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def banner():
    print("=" * 70)
    print("     MULTI-AGENT CLINICAL AI SYSTEM (SHARED MEMORY ARCHITECTURE)     ")
    print("=" * 70)


def load_all():
    """Call the loader ONCE (the old code could load everything twice)."""
    result = DataLoader().load_data()
    if len(result) >= 4:
        return result[0], result[1], result[2], result[3]

    patients, conditions, allergies = result[:3]
    medications = pd.DataFrame()
    if os.path.exists(MED_PATH):
        try:
            try:
                medications = pd.read_csv(MED_PATH, engine="pyarrow")   # fast if pyarrow installed
            except Exception:
                medications = pd.read_csv(MED_PATH)
        except Exception:
            medications = pd.DataFrame()
    return patients, conditions, allergies, medications


def for_patient(df, pid):
    """Hand agents only this patient's rows (falls back to the full frame if no PATIENT column)."""
    if df is None or df.empty or "PATIENT" not in df.columns:
        return df
    return df[df["PATIENT"] == pid]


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
    if is_real(algs, [["No Known Allergies"]]):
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


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        raise SystemExit(0)


def select_patient(patients: pd.DataFrame):
    sample = patients.head(10).reset_index(drop=True)

    print("\nAVAILABLE PATIENT RECORDS")
    print(LINE)
    print(f"{'NO.':<4} | {'PATIENT ID':<38} | {'FIRST NAME':<14} | {'LAST NAME':<14}")
    print(LINE)
    for i, row in enumerate(sample.itertuples(index=False), start=1):
        print(f"{i:<4} | {row.Id:<38} | {row.FIRST:<14} | {row.LAST:<14}")
    print(LINE)

    choice = ask(f"\nSelect Patient Number (1-{len(sample)}) or paste a Patient ID [Default: 1]: ")

    if not choice:
        row = sample.iloc[0]
    elif choice.isdigit() and 1 <= int(choice) <= len(sample):
        row = sample.iloc[int(choice) - 1]
    else:
        match = patients[patients["Id"] == choice]
        if match.empty:
            print(f"[WARN] ID '{choice}' not found in patients table; continuing with it anyway.")
            return choice, "Custom ID"
        row = match.iloc[0]
    return row["Id"], row["FIRST"]


def route(router, query: str):
    try:
        selected = router.route_query(query or "General patient health record review")
        if isinstance(selected, dict):
            selected = selected.get("selected_agents", DEFAULT_AGENTS)
        return selected or DEFAULT_AGENTS
    except Exception as e:
        print(f"[WARN] Router error: {e}")
        return DEFAULT_AGENTS


def run_agents(selected, patient_id, query, patients, conditions, allergies, medications):
    """Run all selected specialist agents in parallel; one failure never stops the rest."""
    jobs = {}
    if "patient" in selected:
        jobs["patient_profile"] = lambda: PatientAgent(patients).get_patient(patient_id)
    if "condition" in selected:
        jobs["conditions"] = lambda: ConditionAgent(for_patient(conditions, patient_id)) \
            .analyze_conditions(patient_id, query=query)
    if "allergy" in selected:
        jobs["allergies"] = lambda: AllergyAgent(for_patient(allergies, patient_id)).analyze_allergies(patient_id)
    if "radiology" in selected:
        jobs["radiology"] = lambda: RadiologyAgent().analyze_imaging(patient_id)
    if "cardiology" in selected:
        jobs["cardiology"] = lambda: CardiologyAgent().analyze_cardiac_risk(patient_id)
    if "observation" in selected:
        jobs["observations"] = lambda: ObservationAgent().analyze_observations(patient_id)
    if not medications.empty:
        jobs["medications"] = lambda: MedicationAgent(for_patient(medications, patient_id)) \
            .analyze_medications(patient_id)

    results, errors = {}, {}

    def call(name, fn):
        try:
            results[name] = fn()
        except Exception as e:
            errors[name] = f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        for name, fn in jobs.items():
            pool.submit(call, name, fn)

    for name, err in errors.items():
        print(f"[WARN] {name} agent failed: {err}")
    return results


def consolidate(consolidator, memory: dict):
    """Returns (narrative, metrics). Always returns something usable."""
    try:
        res = consolidator.consolidate(memory)
        if isinstance(res, dict):
            narrative = res.get("narrative", "")
            metrics = res.get("metrics", {"duplicates_removed": 0})
        else:
            narrative = str(res)
            raw = memory.get("conditions", [])
            uniq = list(dict.fromkeys(raw)) if isinstance(raw, list) else []
            metrics = {"duplicates_removed": max(0, len(raw) - len(uniq)) if isinstance(raw, list) else 0}
        if not narrative or len(narrative.strip()) < 30:
            narrative = build_narrative(memory)
        return narrative, metrics
    except Exception as e:
        print(f"[ERROR] Consolidation failed: {e}. Using raw workspace data.")
        profile = memory.get("patient_profile", {}) or {}
        return (f"Patient Name: {profile.get('Name')} \nRaw Data:\n{memory}", {"duplicates_removed": 0})


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    banner()
    timings = {}
    t_start = time.perf_counter()

    # 1. LOAD DATA
    t = time.perf_counter()
    patients, conditions, allergies, medications = load_all()
    timings["load data"] = time.perf_counter() - t

    # 2-3. PATIENT + QUERY
    patient_id, selected_name = select_patient(patients)
    print(f"[SELECTED PATIENT] ID: {patient_id} ({selected_name})")
    query = ask("Enter Clinical Query: ")

    # 4. INIT MODULES (unused LongTermMemory / KnowledgeGraph removed -> faster startup)
    t = time.perf_counter()
    working_memory = WorkingMemory()
    router, consolidator, synthesizer = PlannerRouter(), MemoryConsolidator(), FinalSynthesizer()
    timings["init modules"] = time.perf_counter() - t

    # STEP 1: ROUTING
    print("\n[STEP 1] ROUTING & QUERY PLANNING")
    print(LINE)
    t = time.perf_counter()
    selected = route(router, query)
    timings["routing"] = time.perf_counter() - t
    print(f"Selected Agents: {', '.join(selected)}")

    # STEP 2: AGENTS (parallel)
    print("\n[STEP 2] EXECUTING SPECIALIST AGENTS -> SHARED WORKSPACE")
    print(LINE)
    t = time.perf_counter()
    results = run_agents(selected, patient_id, query, patients, conditions, allergies, medications)
    for key in ["patient_profile"] + MEMORY_ORDER:           # fixed order, main thread only
        if key in results:
            working_memory.write(key, results[key])
    if "medications" not in results:
        working_memory.write("medications", ["No medications.csv found in data folder."])
    memory = working_memory.show_memory()
    timings["agents (parallel)"] = time.perf_counter() - t

    # STEP 3: CONSOLIDATION
    print("\n[STEP 3] MEMORY CONSOLIDATION & DEDUPLICATION (NOVELTY 1)")
    print(LINE)
    t = time.perf_counter()
    narrative, dedup_metrics = consolidate(consolidator, memory)
    working_memory.write("consolidated_summary", narrative)
    timings["consolidation"] = time.perf_counter() - t
    print(f"Duplicates Removed : {dedup_metrics.get('duplicates_removed', 0)}")
    print(f"\n--- SENDING TO CHIEF DOCTOR (Llama 3.1) ---\n{narrative}\n--- END OF DATA ---\n")

    # STEP 4: FINAL REPORT
    print("\n[STEP 4] FINAL CLINICAL DECISION SUPPORT REPORT")
    print(LINE)
    t = time.perf_counter()
    try:
        final_report = synthesizer.generate_report(
            query=query or "General Clinical Assessment",
            consolidated_memory=narrative,
            patient_medications=memory.get("medications", []),
        )
        print(final_report.replace("===", "").strip())
    except Exception as e:
        print(f"[ERROR] Report Generation Failed: {e}")
        print("--- FALLBACK RAW DATA ---")
        print(narrative)
        final_report = f"CLINICAL SUMMARY (LLM Offline)\n{narrative}"
    timings["report (LLM)"] = time.perf_counter() - t

    # STEP 5: EVALUATION
    try:
        SystemEvaluator().compare(
            baseline_report=f"Raw Unconsolidated Multi-Agent Data:\n{memory}",
            shared_report=final_report,
            dedup_metrics=dedup_metrics,
        )
    except Exception as e:
        print(f"[WARN] Evaluation failed: {e}")

    # TIMING SUMMARY
    print("\n" + LINE)
    print("TIMING")
    for name, secs in timings.items():
        print(f"  {name:<20}: {secs:6.2f}s")
    print(f"  {'TOTAL':<20}: {time.perf_counter() - t_start:6.2f}s (incl. your typing time)")


if __name__ == "__main__":
    main()