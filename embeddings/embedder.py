from sentence_transformers import SentenceTransformer
import numpy as np

class MedicalEmbedder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        print(f"🔄 Loading Embedding Model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"✅ Embedder Ready | Dimension: {self.dimension}")
    
    def embed(self, text: str) -> list:
        if isinstance(text, list):
            text = " ".join(str(x) for x in text)
        return self.model.encode(str(text), convert_to_numpy=True).tolist()
    
    def similarity(self, text1: str, text2: str) -> float:
        emb1 = np.array(self.embed(text1))
        emb2 = np.array(self.embed(text2))
        return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))