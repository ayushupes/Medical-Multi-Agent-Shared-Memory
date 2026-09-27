class ConditionAgent:

    def __init__(self, conditions):
        self.conditions = conditions

    def analyze_conditions(self, patient_id):

        patient_conditions = self.conditions[
            self.conditions["PATIENT"] == patient_id
        ]

        diseases = patient_conditions["DESCRIPTION"].tolist()

        return diseases