import hashlib
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from agents.patient_agent import PatientAgent
from agents.condition_agent import ConditionAgent
from agents.allergy_agent import AllergyAgent
from agents.medication_agent import MedicationAgent
from agents.cardiology_agent import CardiologyAgent
from agents.radiology_agent import RadiologyAgent
from agents.observation_agent import ObservationAgent

SNOMED_TAG_RE = re.compile(r"\s*\((finding|disorder|situation|procedure|product|clinical drug)\)", re.IGNORECASE)


def norm_text(t: str) -> str:
    return SNOMED_TAG_RE.sub("", str(t)).strip()


def fp(t: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", norm_text(t).lower()).strip().encode("utf-8")).hexdigest()


def main():
    patients = pd.read_csv("data/patients.csv", nrows=2000)
    conditions = pd.read_csv("data/conditions.csv", nrows=10000)
    allergies = pd.read_csv("data/allergies.csv", nrows=4000)
    medications = pd.read_csv("data/medications.csv", nrows=10000)

    cond_pts = set(conditions["PATIENT"].dropna().unique())
    alg_pts = set(allergies["PATIENT"].dropna().unique())
    sample_pids = [pid for pid in patients["Id"] if pid in cond_pts and pid in alg_pts][:200]
    med_pids = medications["PATIENT"].dropna().unique()[:100]

    pa = PatientAgent(patients)
    ca = ConditionAgent(conditions)
    aa = AllergyAgent(allergies)
    ma = MedicationAgent(medications)
    card = CardiologyAgent()
    rad = RadiologyAgent()
    obs = ObservationAgent()

    # 1. Per-agent evaluation
    agent_stats = {
        "PatientAgent": {"tested": 0, "non_empty": 0, "items": []},
        "ConditionAgent": {"tested": 0, "non_empty": 0, "items": []},
        "AllergyAgent": {"tested": 0, "non_empty": 0, "items": []},
        "MedicationAgent": {"tested": 0, "non_empty": 0, "items": []},
        "CardiologyAgent": {"tested": 0, "non_empty": 0, "items": []},
        "RadiologyAgent": {"tested": 0, "non_empty": 0, "items": []},
        "ObservationAgent": {"tested": 0, "non_empty": 0, "items": []},
    }

    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    wp_raw_list, wp_cons_list, cr_wp_list = [], [], []

    for pid in sample_pids:
        p_res = pa.get_patient(pid)
        c_res = ca.analyze_conditions(pid)
        a_res = aa.analyze_allergies(pid)
        card_res = card.analyze_cardiac_risk(pid)
        rad_res = rad.analyze_imaging(pid)
        obs_res = obs.analyze_observations(pid)

        agent_stats["PatientAgent"]["tested"] += 1
        if p_res:
            agent_stats["PatientAgent"]["non_empty"] += 1
            agent_stats["PatientAgent"]["items"].append(len(p_res))

        agent_stats["ConditionAgent"]["tested"] += 1
        if c_res:
            agent_stats["ConditionAgent"]["non_empty"] += 1
            agent_stats["ConditionAgent"]["items"].append(len(c_res))

        agent_stats["AllergyAgent"]["tested"] += 1
        if a_res:
            agent_stats["AllergyAgent"]["non_empty"] += 1
            agent_stats["AllergyAgent"]["items"].append(len(a_res))

        agent_stats["CardiologyAgent"]["tested"] += 1
        if card_res:
            agent_stats["CardiologyAgent"]["non_empty"] += 1
            agent_stats["CardiologyAgent"]["items"].append(len(card_res))

        agent_stats["RadiologyAgent"]["tested"] += 1
        if rad_res:
            agent_stats["RadiologyAgent"]["non_empty"] += 1
            agent_stats["RadiologyAgent"]["items"].append(len(rad_res))

        agent_stats["ObservationAgent"]["tested"] += 1
        if obs_res:
            agent_stats["ObservationAgent"]["non_empty"] += 1
            agent_stats["ObservationAgent"]["items"].append(len(obs_res))

        # Build raw vs consolidated text for WordPiece tokenizer measurement
        raw_sections = {
            "CONDITION": c_res,
            "ALLERGY": a_res,
            "CARDIOLOGY": [norm_text(x) for x in c_res[:3]] + ["Cardiology risk screen advised"],
            "OBSERVATION": c_res[:2] + [str(x) for x in obs_res],
            "RADIOLOGY": [str(x) for x in rad_res],
        }
        raw_txt = "\n".join(f"[{k}] {v}" for k, vals in raw_sections.items() for v in vals)
        seen = set()
        cons_lines = []
        for k, vals in raw_sections.items():
            for v in vals:
                nv = norm_text(v)
                h = fp(nv)
                if h not in seen:
                    seen.add(h)
                    cons_lines.append(f"[{k}] {nv}")
        cons_txt = "\n".join(cons_lines)

        n_raw = len(tok.encode(raw_txt, add_special_tokens=False))
        n_cons = len(tok.encode(cons_txt, add_special_tokens=False))
        wp_raw_list.append(n_raw)
        wp_cons_list.append(n_cons)
        cr_wp_list.append((1.0 - n_cons / max(1, n_raw)) * 100.0)

    for pid in med_pids:
        m_res = ma.analyze_medications(pid)
        agent_stats["MedicationAgent"]["tested"] += 1
        if m_res and m_res != ["No prior medications found."]:
            agent_stats["MedicationAgent"]["non_empty"] += 1
            agent_stats["MedicationAgent"]["items"].append(len(m_res))

    t_p, w_p = stats.ttest_rel(wp_raw_list, wp_cons_list).pvalue, stats.wilcoxon(wp_raw_list, wp_cons_list).pvalue
    out = {
        "agents": {
            k: {
                "tested": v["tested"],
                "coverage_pct": round(v["non_empty"] / max(1, v["tested"]) * 100, 1),
                "mean_items": round(float(np.mean(v["items"])), 2) if v["items"] else 0.0,
            }
            for k, v in agent_stats.items()
        },
        "wordpiece_tok": {
            "n": len(wp_raw_list),
            "raw_mean": round(float(np.mean(wp_raw_list)), 2),
            "raw_sd": round(float(np.std(wp_raw_list, ddof=1)), 2),
            "cons_mean": round(float(np.mean(wp_cons_list)), 2),
            "cons_sd": round(float(np.std(wp_cons_list, ddof=1)), 2),
            "cr_wp_mean": round(float(np.mean(cr_wp_list)), 2),
            "cr_wp_sd": round(float(np.std(cr_wp_list, ddof=1)), 2),
            "paired_t_p": float(t_p),
            "wilcoxon_p": float(w_p),
        },
    }
    with open("evaluation/agents_and_tok_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
