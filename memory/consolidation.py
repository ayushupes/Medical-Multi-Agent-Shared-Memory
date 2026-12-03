# memory/consolidation.py
from langchain_ollama import ChatOllama
import json

class MemoryConsolidator:
    def __init__(self, model_name="llama3.1"):
        self.model_name = model_name

    def consolidate(self, working_memory_dict: dict) -> dict:
        formatted_inputs = []
        dedup_stats = {}
        total_raw = 0
        total_unique = 0

        for key, data in working_memory_dict.items():
            if not data: continue
            if isinstance(data, list):
                total_raw += len(data)
                unique_list = list(dict.fromkeys(data))
                total_unique += len(unique_list)
                removed = len(data) - len(unique_list)
                if removed > 0: dedup_stats[key] = removed
                formatted_inputs.append(f"[{key.upper()}]\n" + "\n".join(f"- {i}" for i in unique_list))
            elif isinstance(data, dict):
                formatted_inputs.append(f"[{key.upper()}]\n" + json.dumps(data, indent=2))
            else:
                formatted_inputs.append(f"[{key.upper()}]\n{data}")

        raw_block = "\n\n".join(formatted_inputs)

        try:
            llm = ChatOllama(model=self.model_name, base_url="http://localhost:11434", temperature=0.1)
            res = llm.invoke(f"""Consolidate these multi-agent clinical findings into one concise summary. Merge duplicates and group related facts.

DATA:
{raw_block}

CONSOLIDATED SUMMARY:""")
            text = res.content.strip()
        except Exception:
            text = raw_block

        return {
            "narrative": text,
            "metrics": {
                "raw_items": total_raw,
                "unique_items": total_unique,
                "duplicates_removed": sum(dedup_stats.values()),
                "dedup_details": dedup_stats
            }
        }