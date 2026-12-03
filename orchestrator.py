from agents.patient_agent import PatientAgent
from agents.condition_agent import ConditionAgent
from agents.allergy_agent import AllergyAgent
from agents.radiology_agent import RadiologyAgent
from agents.cardiology_agent import CardiologyAgent
from agents.observation_agent import ObservationAgent

from memory.working_memory import WorkingMemory
from memory.long_term_memory import LongTermMemory
from memory.knowledge_graph import MedicalKnowledgeGraph
from memory.consolidation import MemoryConsolidator
from planner.router import PlannerRouter
from synthesis.final_synthesis import FinalSynthesizer

class MedicalOrchestrator:
    def __init__(self, patients, conditions, allergies):
        self.patient_agent = PatientAgent(patients)
        self.condition_agent = ConditionAgent(conditions)
        self.allergy_agent = AllergyAgent(allergies)
        self.radiology_agent = RadiologyAgent()
        self.cardiology_agent = CardiologyAgent()
        self.observation_agent = ObservationAgent()
        
        self.working_memory = WorkingMemory()
        self.long_term_memory = LongTermMemory()
        self.knowledge_graph = MedicalKnowledgeGraph()
        
        self.router = PlannerRouter()
        self.consolidator = MemoryConsolidator()
        self.synthesizer = FinalSynthesizer()
    
    def process(self, patient_id: str, query: str) -> dict:
        routing = self.router.route_query(query)
        selected = routing["selected_agents"]
        
        if "patient" in selected:
            profile = self.patient_agent.get_patient(patient_id)
            if profile:
                self.working_memory.write("patient_profile", profile)
                self.knowledge_graph.add_patient_node(patient_id, profile)
        
        if "condition" in selected:
            conds = self.condition_agent.analyze_conditions(patient_id)
            self.working_memory.write("conditions", conds)
            for c in conds:
                self.knowledge_graph.add_condition(patient_id, c)
                self.long_term_memory.store(patient_id, c, "condition_agent")
        
        if "allergy" in selected:
            allergies = self.allergy_agent.analyze_allergies(patient_id)
            self.working_memory.write("allergies", allergies)
            for a in allergies:
                self.knowledge_graph.add_allergy(patient_id, a)
        
        if "radiology" in selected:
            scans = self.radiology_agent.analyze_imaging(patient_id)
            self.working_memory.write("radiology", scans)
        
        if "cardiology" in selected:
            cardiac = self.cardiology_agent.analyze_cardiac_risk(patient_id)
            self.working_memory.write("cardiology", cardiac)
        
        if "observation" in selected:
            obs = self.observation_agent.analyze_observations(patient_id)
            self.working_memory.write("observations", obs)
        
        memory_snap = self.working_memory.show_memory()
        consolidated = self.consolidator.consolidate(memory_snap)
        
        unique_conds = consolidated.get("unique_conditions", [])
        allergies_list = memory_snap.get("allergies", [])
        
        kg_insights = {"safe_drugs": [], "unsafe_drugs": [], "risks": []}
        for cond in unique_conds:
            t = self.knowledge_graph.get_safe_treatments(cond, allergies_list)
            kg_insights["safe_drugs"].extend(t["safe_drugs"])
            kg_insights["unsafe_drugs"].extend(t["unsafe_drugs"])
        kg_insights["risks"] = self.knowledge_graph.get_risks(unique_conds)
        
        final_report = self.synthesizer.generate_report(query, consolidated, kg_insights)
        
        return {
            "routing": routing,
            "consolidated": consolidated,
            "kg_insights": kg_insights,
            "final_report": final_report
        }