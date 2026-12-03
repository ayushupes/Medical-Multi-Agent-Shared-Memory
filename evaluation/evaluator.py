# evaluation/evaluator.py
from embeddings.embedder import MedicalEmbedder

class SystemEvaluator:
    def __init__(self):
        self.embedder = MedicalEmbedder()

    def compare(self, baseline_report: str, shared_report: str, dedup_metrics: dict):
        sim = self.embedder.similarity(baseline_report, shared_report)
        base_tokens = len(baseline_report) // 4
        shared_tokens = len(shared_report) // 4
        removed = dedup_metrics.get("duplicates_removed", 0)

        print("\n" + "=" * 70)
        print("SYSTEM EVALUATION: BASELINE vs SHARED MEMORY")
        print("=" * 70)
        print(f"  [1] Duplicates Filtered   : {removed}")
        if dedup_metrics.get("dedup_details"):
            print(f"      Breakdown             : {dedup_metrics['dedup_details']}")
        print(f"  [2] Token Optimization    :")
        print(f"      Baseline Volume       : ~{base_tokens} tokens")
        print(f"      Optimized Volume      : ~{shared_tokens} tokens")
        print(f"      Reduction             : ~{max(0, base_tokens - shared_tokens)} tokens")
        print(f"  [3] Semantic Similarity   : {sim:.3f} (information integrity check)")
        print("=" * 70)