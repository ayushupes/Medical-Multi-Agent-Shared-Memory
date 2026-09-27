import pandas as pd


class DataLoader:

    def __init__(self):
        self.patients = None
        self.conditions = None
        self.allergies = None

    def load_data(self):

        self.patients = pd.read_csv("data/patients.csv")
        self.conditions = pd.read_csv("data/conditions.csv")
        self.allergies = pd.read_csv("data/allergies.csv")

        print("All datasets loaded successfully!")

        return (
            self.patients,
            self.conditions,
            self.allergies
        )