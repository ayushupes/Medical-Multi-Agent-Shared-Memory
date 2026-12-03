# planner/router.py
from langchain_ollama import ChatOllama
import json
import re

class PlannerRouter:
    def __init__(self, model_name="llama3.1"):
        self.model_name = model_name
        self.available_agents = [
            "patient", "condition", "allergy", 
            "radiology", "cardiology", "observation", "medication"
        ]

    def route_query(self, query: str) -> list:
        try:
            llm = ChatOllama(
                model=self.model_name, 
                base_url="http://localhost:11434", 
                temperature=0.1
            )
            
            prompt = f"""You are an Expert Medical Query Router. Analyze the user query and select ALL relevant specialist agents.

SPECIALIST AGENT DOMAIN RULES:
- "patient": Patient demographics (name, age, gender, location). Always include.
- "cardiology": MUST INCLUDE for chest pain, heart issues, blood pressure, ECG, cardiac risks, shortness of breath.
- "radiology": MUST INCLUDE for chest pain, cough, imaging, X-ray, CT scan, MRI, lungs.
- "condition": Past and active medical history, diagnoses.
- "observation": Vital signs, fever, SpO2, blood lab tests, WBC count.
- "allergy": Drug safety, allergic reactions, penicillin safety.
- "medication": Current/past drug prescriptions, active medicines.

USER QUERY: "{query}"

Respond ONLY with a JSON array of agent names needed. 
Example for chest pain: ["patient", "condition", "cardiology", "radiology", "observation"]

JSON Array:"""

            res = llm.invoke(prompt)
            content = res.content.strip()

            # Clean markdown formatting if present
            if "```" in content:
                content = content.split("```")[1].replace("json", "").strip()

            # Extract JSON Array using Regex
            match = re.search(r'\[.*?\]', content, re.DOTALL)
            if match:
                content = match.group(0)

            agents = json.loads(content)
            selected = [a for a in agents if a in self.available_agents]
            
            return selected if selected else ["patient", "condition", "cardiology", "radiology"]

        except Exception:
            # Smart Fallback Keyword Routing
            query_lower = query.lower()
            selected = ["patient", "condition"]

            if any(w in query_lower for w in ["chest", "heart", "bp", "cardiac", "pain", "breath"]):
                selected.extend(["cardiology", "radiology"])
            if any(w in query_lower for w in ["fever", "vital", "temp", "lab", "blood"]):
                selected.append("observation")
            if any(w in query_lower for w in ["allergy", "allergic", "reaction"]):
                selected.append("allergy")
            if any(w in query_lower for w in ["drug", "medicine", "pill", "prescription"]):
                selected.append("medication")

            return list(set(selected))