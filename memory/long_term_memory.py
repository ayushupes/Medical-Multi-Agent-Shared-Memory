import chromadb, uuid
from embeddings.embedder import MedicalEmbedder
from datetime import datetime

class LongTermMemory:
    def __init__(self, persist_dir="./vector_db", collection_name="patient_history"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embedder = MedicalEmbedder()
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        print(f"✅ Long-Term Vector Memory Ready")
    
    def store(self, patient_id: str, content: str, source_agent: str):
        doc_id = f"{patient_id}_{source_agent}_{uuid.uuid4().hex[:8]}"
        meta = {"patient_id": patient_id, "source_agent": source_agent, "timestamp": datetime.now().isoformat()}
        embedding = self.embedder.embed(content)
        self.collection.add(documents=[str(content)], embeddings=[embedding], metadatas=[meta], ids=[doc_id])
    
    def semantic_search(self, query: str, patient_id: str = None, n_results: int = 3) -> list:
        query_embedding = self.embedder.embed(query)
        where_filter = {"patient_id": patient_id} if patient_id else None
        results = self.collection.query(query_embeddings=[query_embedding], n_results=n_results, where=where_filter)
        findings = []
        if results and results['documents'] and len(results['documents']) > 0:
            for i, doc in enumerate(results['documents'][0]):
                findings.append({"content": doc, "metadata": results['metadatas'][0][i] if results['metadatas'] else {}})
        return findings