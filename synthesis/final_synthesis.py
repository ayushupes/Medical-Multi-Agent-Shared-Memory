# synthesis/final_synthesis.py
from langchain_ollama import ChatOllama

class FinalSynthesizer:
    def __init__(self, model_name="llama3.1"):
        self.model_name = model_name

    def generate_report(self, query: str, consolidated_memory: str, 
                        kg_insights: dict = None, past_history: list = None,
                        patient_medications: list = None):
        """
        Generates Final Clinical Decision Support Report with EXPLICIT Treatment & Medications.
        """
        # Build Meds String
        med_str = ""
        if patient_medications and len(patient_medications) > 0:
            med_list = "\n".join([f"- {m}" for m in patient_medications])
            med_str = f"""
CURRENT ACTIVE/PAST MEDICATIONS (Patient Record):
{med_list}
"""
        else:
            med_str = """
CURRENT MEDICATIONS: No active/past medications found on file.
"""

        # Build KG Safety String (Drug Interactions)
        kg_safe = ""
        if kg_insights:
            safe_drugs = kg_insights.get("safe_drugs", [])
            unsafe_drugs = kg_insights.get("unsafe_drugs", [])
            kg_safe = f"""
DRUG SAFETY CHECK (Knowledge Graph):
- Safe Drug Options: {', '.join(safe_drugs) if safe_drugs else 'To be evaluated'}
- Contraindicated / Risk Drugs: {unsafe_drugs if unsafe_drugs else 'None identified'}
"""
            
        prompt = f"""You are the Chief Medical AI Officer providing a Clinical Decision Support Summary for an attending clinician.

CLINICAL QUERY: {query}

CONSOLIDATED CLINICAL CONTEXT:
{consolidated_memory}
{med_str}{kg_safe}

Strictly generate the following exact structured clinical report:

## 1. PATIENT OVERVIEW & CHIEF COMPLAINTS
(Summarize who this patient is and why they came today)

## 2. DIFFERENTIAL DIAGNOSES & CONFIRMED FINDINGS
(List diagnoses ranked by likelihood with evidence)

## 3. DRUG SAFETY & ALLERGY ALERTS
(Explicitly warn about drug interactions if any)

## 4. FINAL TREATMENT PLAN & PRESCRIBED MEDICINES ⭐
**(MANDATORY SECTION - Do NOT skip!)**
- List EXACT medicine names (Generic Names preferred)
- Include Dosage (mg/ml) & Frequency (e.g., 500mg twice daily)
- Specify Duration (e.g., for 5 days)
- If no prior allergies exist, choose standard first-line therapy for confirmed diagnosis.
- Mention non-pharmacological recommendations too (rest, ice, physiotherapy).

## 5. RED FLAGS & FOLLOW-UP STEPS
(Urgent referrals or next consultation timeline)
"""
        
        try:
            llm = ChatOllama(model=self.model_name, base_url="http://localhost:11434", temperature=0.25)
            res = llm.invoke(prompt)
            return res.content.strip()
        except Exception as e:
            # Fallback with template (in case Ollama offline)
            return f"""
--- CLINICAL DECISION SUPPORT SUMMARY ---

PATIENT QUERY: {query}

DIAGNOSES FOUND IN RECORDS:
{consolidated_context.split(chr(10))[0] if consolidated_context else 'N/A'}

RECOMMENDED ACTION:
Please consult physical physician or Rheumatologist for specific Joint Pain management plan.
Current Medication records need review by specialist.

(Note: Full LLM prescribing capability requires Llama 3.1 connection active).
"""