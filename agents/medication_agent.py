# agents/medication_agent.py
import re
import pandas as pd

class MedicationAgent:
    def __init__(self, medications_df):
        self.medications_df = medications_df

    def analyze_medications(self, patient_id: str) -> list:
        """Fetches active/past medications for the patient from CSV"""
        if self.medications_df is None or not isinstance(self.medications_df, pd.DataFrame) or self.medications_df.empty:
            return ["No prior medications found."]

        id_col = "PATIENT" if "PATIENT" in self.medications_df.columns else ("PATIENT_ID" if "PATIENT_ID" in self.medications_df.columns else None)
        desc_col = "DESCRIPTION" if "DESCRIPTION" in self.medications_df.columns else ("MEDICATION" if "MEDICATION" in self.medications_df.columns else None)

        if not id_col or not desc_col:
            return ["No prior medications found."]

        patient_records = self.medications_df[self.medications_df[id_col] == patient_id]
        if patient_records.empty:
            return ["No prior medications found."]

        raw_meds = patient_records[desc_col].dropna().astype(str).tolist()
        cleaned_meds = [re.sub(r'\s*\((product|clinical drug)\)', '', m, flags=re.IGNORECASE).strip() for m in raw_meds]
        unique_meds = list(dict.fromkeys(cleaned_meds))

        return unique_meds if unique_meds else ["No prior medications found."]