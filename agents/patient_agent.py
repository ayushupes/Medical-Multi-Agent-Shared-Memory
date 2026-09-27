class PatientAgent:

    def __init__(self, patients):
        self.patients = patients

    def get_patient(self, patient_id):

        # Search patient using Patient ID
        patient = self.patients[self.patients["Id"] == patient_id]

        # If patient not found
        if patient.empty:
            return None

        # Get first matching record
        patient = patient.iloc[0]

        # Create Patient Profile
        profile = {
            "Patient_ID": patient["Id"],
            "Name": patient["FIRST"] + " " + patient["LAST"],
            "Gender": patient["GENDER"],
            "BirthDate": patient["BIRTHDATE"],
            "City": patient["CITY"],
            "State": patient["STATE"]
        }

        return profile