class AllergyAgent:

    def __init__(self, allergies):
        self.allergies = allergies

    def analyze_allergies(self, patient_id):

        patient_allergies = self.allergies[
            self.allergies["PATIENT"] == patient_id
        ]

        allergy_list = patient_allergies["DESCRIPTION"].tolist()

        return allergy_list