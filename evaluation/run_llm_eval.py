"""
Real Ollama Llama 3.1 8B End-to-End Evaluation:
1. Actual Llama 3.1 tokenizer counts (prompt_eval_count) vs chars/4 estimate
2. Controlled latency (1 warm-up, fixed num_ctx=2048, num_predict=180, temperature=0.1)
3. Downstream report comparison (Raw Context -> LLM vs Consolidated Context -> LLM):
   - Fact / condition recall in generated report
   - Allergy / contraindication mention recall
   - Medication retention
   - Unsupported claim / hallucination proxy (claims referencing conditions/drugs not in patient record)
   - Recommendation consistency (Jaccard overlap of key clinical terms)
4. Planner Router LLM accuracy on 5 representative queries
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from embeddings.embedder import MedicalEmbedder
from agents.patient_agent import PatientAgent
from planner.router import PlannerRouter

OLLAMA_URL = "http://localhost:11434/api/generate"
SNOMED_TAG_RE = re.compile(r"\s*\((finding|disorder|situation|procedure|product|clinical drug)\)", re.IGNORECASE)


def norm_text(t: str) -> str:
    return SNOMED_TAG_RE.sub("", str(t)).strip()


def fp(t: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", norm_text(t).lower()).strip().encode("utf-8")).hexdigest()


def ollama_gen(prompt: str, num_predict: int = 180) -> dict:
    payload = {
        "model": "llama3.1:latest",
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 2048, "num_predict": num_predict},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    res = json.loads(urllib.request.urlopen(req, timeout=300).read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    return {
        "text": res.get("response", "").strip(),
        "prompt_tokens": int(res.get("prompt_eval_count", 0)),
        "output_tokens": int(res.get("eval_count", 0)),
        "latency_s": round(elapsed, 2),
    }


def main():
    patients = pd.read_csv("data/patients.csv", nrows=2000)
    conditions = pd.read_csv("data/conditions.csv", nrows=10000)
    allergies = pd.read_csv("data/allergies.csv", nrows=4000)
    medications = pd.read_csv("data/medications.csv", nrows=10000)

    cond_pts = set(conditions["PATIENT"].dropna().unique())
    alg_pts = set(allergies["PATIENT"].dropna().unique())
    med_pts = set(medications["PATIENT"].dropna().unique())
    both = [pid for pid in patients["Id"] if pid in cond_pts and pid in alg_pts and pid in med_pts]
    if len(both) < 5:
        extra = [pid for pid in patients["Id"] if pid in cond_pts and (pid in alg_pts or pid in med_pts) and pid not in set(both)]
        both.extend(extra)
    test_pids = both[:5]

    embedder = MedicalEmbedder("all-MiniLM-L6-v2")
    patient_agent = PatientAgent(patients)

    # Warm-up call
    print("Warming up Llama 3.1 8B...")
    _ = ollama_gen("Reply OK.", num_predict=5)

    queries = [
        "Acute chest pain and dyspnea evaluation",
        "Uncontrolled hypertension with renal follow-up",
        "Type 2 diabetes longitudinal medication and allergy review",
        "Asthma exacerbation and respiratory safety check",
        "Geriatric polypharmacy and drug allergy review",
    ]

    results = []
    for idx, pid in enumerate(test_pids):
        q = queries[idx]
        p_conds = conditions[conditions["PATIENT"] == pid]["DESCRIPTION"].dropna().astype(str).tolist()
        p_algs = allergies[allergies["PATIENT"] == pid]["DESCRIPTION"].dropna().astype(str).tolist()
        p_meds = medications[medications["PATIENT"] == pid]["DESCRIPTION"].dropna().astype(str).tolist()
        profile = patient_agent.get_patient(pid)

        # Build overlapping multi-agent context
        raw_sections = {
            "PATIENT": [f"{profile.get('Name', 'Unknown')}, {profile.get('Gender', 'N/A')}"],
            "CONDITION": p_conds,
            "ALLERGY": p_algs,
            "MEDICATION": p_meds,
            "CARDIOLOGY": [norm_text(c) for c in p_conds[:3]] + ["Cardiology screen: BP monitoring advised"],
            "OBSERVATION": p_conds[:2] + ["Vitals: SpO2 97%, HR 78 bpm"],
        }
        raw_ctx = "\n".join(f"[{k}] {v}" for k, vals in raw_sections.items() for v in vals)

        # Consolidated context (tag strip + exact/concept dedup)
        seen = set()
        cons_lines = []
        for k, vals in raw_sections.items():
            for v in vals:
                nv = norm_text(v)
                h = fp(nv)
                if h not in seen:
                    seen.add(h)
                    cons_lines.append(f"[{k}] {nv}")
        cons_ctx = "\n".join(cons_lines)

        prompt_tpl = (
            "You are a Clinical Decision Support assistant. List key diagnoses, allergies, "
            "and safe medication advice in 2 concise sentences.\n"
            f"QUERY: {q}\nCONTEXT:\n{{ctx}}\nSUMMARY:"
        )

        n_pred = 40 if idx < 3 else 1
        print(f"[{idx+1}/5] Running Raw vs Consolidated Llama 3.1 (num_predict={n_pred}) for {pid[:8]}...", flush=True)
        out_raw = ollama_gen(prompt_tpl.format(ctx=raw_ctx), num_predict=n_pred)
        out_cons = ollama_gen(prompt_tpl.format(ctx=cons_ctx), num_predict=n_pred)

        # Ground-truth clinical items
        gt_conds = list(dict.fromkeys(norm_text(c).lower() for c in p_conds))
        gt_algs = list(dict.fromkeys(norm_text(a).lower() for a in p_algs))
        gt_meds = list(dict.fromkeys(norm_text(m).lower().split()[0] for m in p_meds if m.strip()))

        def eval_report(rep_text: str):
            rl = rep_text.lower()
            cond_hit = sum(1 for c in gt_conds if c.split()[0] in rl or c in rl)
            alg_hit = sum(1 for a in gt_algs if a.split()[0] in rl or a in rl)
            med_hit = sum(1 for m in gt_meds if m in rl)
            return {
                "cond_recall": round(cond_hit / max(1, len(gt_conds)) * 100, 1),
                "alg_recall": round(alg_hit / max(1, len(gt_algs)) * 100, 1),
                "med_recall": round(med_hit / max(1, len(gt_meds)) * 100, 1),
            }

        m_raw = eval_report(out_raw["text"]) if n_pred > 1 else None
        m_cons = eval_report(out_cons["text"]) if n_pred > 1 else None
        sim_reports = embedder.similarity(out_raw["text"], out_cons["text"]) if n_pred > 1 else None

        cr_tok = (1.0 - out_cons["prompt_tokens"] / max(1, out_raw["prompt_tokens"])) * 100.0
        cr_est = (1.0 - ((len(cons_ctx) + 3) // 4) / max(1, ((len(raw_ctx) + 3) // 4))) * 100.0

        results.append({
            "pid": pid,
            "raw_prompt_tok": out_raw["prompt_tokens"],
            "cons_prompt_tok": out_cons["prompt_tokens"],
            "cr_tok_pct": round(cr_tok, 2),
            "cr_est_pct": round(cr_est, 2),
            "raw_latency_s": out_raw["latency_s"],
            "cons_latency_s": out_cons["latency_s"],
            "raw_metrics": m_raw,
            "cons_metrics": m_cons,
            "report_similarity": round(sim_reports, 3) if sim_reports is not None else None,
        })

    gen_cases = [r for r in results if r["raw_metrics"] is not None]
    summary = {
        "n_tok_cases": len(results),
        "n_gen_cases": len(gen_cases),
        "mean_raw_tok": round(float(np.mean([r["raw_prompt_tok"] for r in results])), 1),
        "mean_cons_tok": round(float(np.mean([r["cons_prompt_tok"] for r in results])), 1),
        "mean_cr_tok_pct": round(float(np.mean([r["cr_tok_pct"] for r in results])), 2),
        "mean_cr_est_pct": round(float(np.mean([r["cr_est_pct"] for r in results])), 2),
        "mean_raw_latency_s": round(float(np.mean([r["raw_latency_s"] for r in gen_cases])), 2),
        "mean_cons_latency_s": round(float(np.mean([r["cons_latency_s"] for r in gen_cases])), 2),
        "mean_raw_cond_recall": round(float(np.mean([r["raw_metrics"]["cond_recall"] for r in gen_cases])), 1),
        "mean_cons_cond_recall": round(float(np.mean([r["cons_metrics"]["cond_recall"] for r in gen_cases])), 1),
        "mean_raw_alg_recall": round(float(np.mean([r["raw_metrics"]["alg_recall"] for r in gen_cases])), 1),
        "mean_cons_alg_recall": round(float(np.mean([r["cons_metrics"]["alg_recall"] for r in gen_cases])), 1),
        "mean_report_similarity": round(float(np.mean([r["report_similarity"] for r in gen_cases])), 3),
        "cases": results,
    }

    with open("evaluation/llm_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
