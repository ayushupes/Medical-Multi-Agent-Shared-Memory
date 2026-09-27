from src.data_loader import DataLoader
from agents.patient_agent import PatientAgent
from agents.condition_agent import ConditionAgent
from agents.allergy_agent import AllergyAgent
from memory.working_memory import WorkingMemory

# =====================================================
# Load Datasets
# =====================================================

print("=" * 60)
print("      MULTI-AGENT SHARED MEMORY SYSTEM")
print("=" * 60)

loader = DataLoader()

patients, conditions, allergies = loader.load_data()

print("\nDatasets Loaded Successfully")
print("✔ patients.csv")
print("✔ conditions.csv")
print("✔ allergies.csv")


# =====================================================
# Show Available Patients
# =====================================================

print("\n" + "=" * 60)
print("AVAILABLE PATIENTS")
print("=" * 60)

print(patients[["Id", "FIRST", "LAST"]].head(10))

patient_id = input("\nEnter Patient ID: ").strip()


# =====================================================
# Working Memory
# =====================================================

working_memory = WorkingMemory()


# =====================================================
# Patient Agent
# =====================================================

print("\n" + "=" * 60)
print("PATIENT AGENT")
print("=" * 60)

patient_agent = PatientAgent(patients)

profile = patient_agent.get_patient(patient_id)

if profile is None:
    print("\n❌ Patient Not Found!")
    exit()

working_memory.write("patient_profile", profile)

print(f"Patient ID : {profile['Patient_ID']}")
print(f"Name       : {profile['Name']}")
print(f"Gender     : {profile['Gender']}")
print(f"Birth Date : {profile['BirthDate']}")
print(f"City       : {profile['City']}")
print(f"State      : {profile['State']}")

print("\n✔ Patient Profile Stored in Working Memory")


# =====================================================
# Condition Agent
# =====================================================

print("\n" + "=" * 60)
print("CONDITION AGENT")
print("=" * 60)

condition_agent = ConditionAgent(conditions)

diseases = condition_agent.analyze_conditions(patient_id)

working_memory.write("conditions", diseases)

print("Conditions Found:")

if diseases:
    for disease in diseases:
        print(f"• {disease}")
else:
    print("No Conditions Found")

print("\n✔ Conditions Stored in Working Memory")


# =====================================================
# Allergy Agent
# =====================================================

print("\n" + "=" * 60)
print("ALLERGY AGENT")
print("=" * 60)

allergy_agent = AllergyAgent(allergies)

patient_allergies = allergy_agent.analyze_allergies(patient_id)

working_memory.write("allergies", patient_allergies)

print("Allergies Found:")

if patient_allergies:
    for allergy in patient_allergies:
        print(f"• {allergy}")
else:
    print("No Allergies Found")

print("\n✔ Allergies Stored in Working Memory")


# =====================================================
# Shared Memory
# =====================================================

print("\n" + "=" * 60)
print("WORKING MEMORY")
print("=" * 60)

memory = working_memory.show_memory()

for key, value in memory.items():
    print(f"\n{key.upper()}")
    print(value)


