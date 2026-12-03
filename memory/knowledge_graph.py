import networkx as nx, matplotlib.pyplot as plt

class MedicalKnowledgeGraph:
    def __init__(self):
        self.graph = nx.DiGraph()
        self._load_ontology()
        print("✅ Knowledge Graph Initialized")
    
    def _load_ontology(self):
        self.graph.add_edge("Penicillin", "Amoxicillin", relation="class_of")
        self.graph.add_edge("Otitis media", "Amoxicillin", relation="treated_by")
        self.graph.add_edge("Otitis media", "Azithromycin", relation="alternative_treatment")
        self.graph.add_edge("COVID-19", "Paxlovid", relation="treated_by")
        self.graph.add_edge("Fever", "Paracetamol", relation="treated_by")
        self.graph.add_edge("Hypertension", "Cardiac Risk", relation="increases")
        self.graph.add_edge("COVID-19", "Respiratory Risk", relation="increases")
    
    def add_patient_node(self, patient_id: str, profile: dict):
        self.graph.add_node(patient_id, type="patient", **profile)
    
    def add_condition(self, patient_id: str, condition: str):
        self.graph.add_node(condition, type="condition")
        self.graph.add_edge(patient_id, condition, relation="has_condition")
    
    def add_allergy(self, patient_id: str, allergy: str):
        self.graph.add_node(allergy, type="allergy")
        self.graph.add_edge(patient_id, allergy, relation="allergic_to")
    
    def get_safe_treatments(self, condition: str, patient_allergies: list) -> dict:
        safe, unsafe = [], []
        if condition in self.graph:
            for neighbor in self.graph.successors(condition):
                rel = self.graph[condition][neighbor].get("relation")
                if rel in ["treated_by", "alternative_treatment"]:
                    is_safe = True
                    for allergy in patient_allergies:
                        if allergy.lower() in neighbor.lower():
                            is_safe = False
                            unsafe.append({"drug": neighbor, "reason": f"Allergic to {allergy}"})
                    if is_safe:
                        safe.append(neighbor)
        return {"safe_drugs": safe, "unsafe_drugs": unsafe}

    def get_risks(self, conditions: list) -> list:
        risks = []
        for cond in conditions:
            if cond in self.graph:
                for neighbor in self.graph.successors(cond):
                    if self.graph[cond][neighbor].get("relation") == "increases":
                        risks.append(f"{cond} → {neighbor}")
        return risks

    def visualize(self, save_path="knowledge_graph.png"):
        plt.figure(figsize=(10, 7))
        pos = nx.spring_layout(self.graph)
        nx.draw(self.graph, pos, with_labels=True, node_color="skyblue", node_size=1500, font_size=8)
        plt.savefig(save_path)
        plt.close()
        return save_path