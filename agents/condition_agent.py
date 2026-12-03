# agents/condition_agent.py
from embeddings.embedder import MedicalEmbedder

class ConditionAgent:
    def __init__(self, conditions_df):
        self.conditions_df = conditions_df
        try:
            self.embedder = MedicalEmbedder()
        except Exception:
            self.embedder = None

    def analyze_conditions(self, patient_id: str, query: str = None) -> list:
        """
        Patient conditions fetch + optional query-based semantic filtering.
        """
        if self.conditions_df is None or self.conditions_df.empty:
            return []

        # PATIENT column name check (dataset me 'PATIENT' ya 'PATIENT_ID' ho sakta hai)
        id_col = "PATIENT" if "PATIENT" in self.conditions_df.columns else "PATIENT_ID"
        desc_col = "DESCRIPTION" if "DESCRIPTION" in self.conditions_df.columns else "DESCRIPTION"

        patient_records = self.conditions_df[self.conditions_df[id_col] == patient_id]
        if patient_records.empty:
            return []

        raw_conditions = patient_records[desc_col].dropna().astype(str).tolist()
        unique_conditions = list(dict.fromkeys(raw_conditions))

        # No query → return all unique conditions
        if not query or not self.embedder:
            return unique_conditions

        # Semantic filter: keep only conditions related to the query
        relevant = []
        for cond in unique_conditions:
            try:
                sim = self.embedder.similarity(query, cond)
                if sim > 0.22:          # threshold (adjustable)
                    relevant.append(cond)
            except Exception:
                relevant.append(cond)   # safety fallback

        # Agar kuch na mile toh saari conditions return karo (safe)
        return relevant if relevant else unique_conditions