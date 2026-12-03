# agents/radiology_agent.py

class RadiologyAgent:
    def __init__(self, data=None):
        self.data = data

    def analyze_imaging(self, patient_id: str) -> list:
        """Patient ke radiology/imaging findings extract karta hai"""
        # Dataframe check
        if self.data is not None and not self.data.empty and 'PATIENT' in self.data.columns:
            patient_scans = self.data[self.data['PATIENT'] == patient_id]
            if not patient_scans.empty and 'DESCRIPTION' in patient_scans.columns:
                return patient_scans['DESCRIPTION'].dropna().tolist()

        # Simulated fallback for synthetic EHR data
        return [
            "Chest X-Ray: Bilateral pulmonary infiltrates noted (consistent with respiratory infection/COVID-19)",
            "CT Scan Head: Normal, no acute intracranial abnormality"
        ]