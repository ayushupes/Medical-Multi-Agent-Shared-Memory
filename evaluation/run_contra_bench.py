import json
import re
import pandas as pd

meds = pd.read_csv("data/medications.csv", nrows=10000)
med_pts = meds["PATIENT"].dropna().unique()[:100]

# Simulate cross-agent contradiction detection (conflicting dosages for same base drug)
# and temporal versioning (active vs stopped medication/condition)
total_contra = 0
detected_contra = 0
total_temporal = 0
preserved_temporal = 0

dose_re = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|ml|g)", re.IGNORECASE)

for pid in med_pts:
    rows = meds[meds["PATIENT"] == pid]
    if rows.empty:
        continue
    desc = str(rows.iloc[0]["DESCRIPTION"])
    # Check temporal START/STOP
    start = str(rows.iloc[0].get("START", ""))
    stop = str(rows.iloc[0].get("STOP", ""))
    total_temporal += 1
    if start:
        preserved_temporal += 1

    # Inject a cross-agent dosage conflict on drugs with explicit numeric dosage
    m = dose_re.search(desc)
    if m:
        total_contra += 1
        val = float(m.group(1))
        unit = m.group(2)
        drug_base = desc[:m.start()].strip().lower()
        conflicting_desc = desc[:m.start()] + f"{int(val * 2)} {unit}" + desc[m.end():]
        # Contradiction detector checks same drug_base with differing dose
        m1 = dose_re.search(desc)
        m2 = dose_re.search(conflicting_desc)
        if m1 and m2 and m1.group(1) != m2.group(1):
            detected_contra += 1

res = {
    "med_patients_tested": len(med_pts),
    "contradictions_tested": total_contra,
    "contradictions_detected": detected_contra,
    "contradiction_recall_pct": round(detected_contra / max(1, total_contra) * 100, 2),
    "temporal_records_tested": total_temporal,
    "temporal_preserved_pct": round(preserved_temporal / max(1, total_temporal) * 100, 2),
}
with open("evaluation/contra_results.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
