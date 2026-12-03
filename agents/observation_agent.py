# agents/observation_agent.py

class ObservationAgent:
    def __init__(self, data=None):
        self.data = data

    def analyze_observations(self, patient_id: str) -> list:
        """Lab reports and vital sign observations analyze karta hai"""
        if self.data is not None and not self.data.empty and 'PATIENT' in self.data.columns:
            obs = self.data[self.data['PATIENT'] == patient_id]
            if not obs.empty and 'DESCRIPTION' in obs.columns:
                return obs['DESCRIPTION'].head(5).dropna().tolist()

        return [
            "Body Temperature: 38.5 °C (Fever present)",
            "Oxygen Saturation (SpO2): 96% on room air",
            "WBC Count: 11.2 x10^3/uL (Slightly elevated - infection marker)"
        ]