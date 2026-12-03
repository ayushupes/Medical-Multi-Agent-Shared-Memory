# src/data_loader.py
import pandas as pd
import os


class DataLoader:

    def __init__(self):
        self.patients = None
        self.conditions = None
        self.allergies = None
        self.medications = None

    def load_data(self, nrows=2000):

        # nrows lagane se RAM memory crash (MemoryError) nahi hoga
        self.patients = pd.read_csv("data/patients.csv", nrows=nrows)
        self.conditions = pd.read_csv("data/conditions.csv", nrows=nrows * 5)
        self.allergies = pd.read_csv("data/allergies.csv", nrows=nrows * 2)

        med_path = "data/medications.csv"
        if os.path.exists(med_path):
            self.medications = pd.read_csv(med_path, nrows=nrows * 5)
            print("All datasets (including medications.csv) loaded successfully!")
        else:
            self.medications = pd.DataFrame()
            print("Loaded basic datasets (medications.csv not found).")

        return (
            self.patients,
            self.conditions,
            self.allergies,
            self.medications
        )