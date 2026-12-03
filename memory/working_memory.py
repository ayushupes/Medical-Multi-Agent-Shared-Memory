# memory/working_memory.py
import json
import redis

class WorkingMemory:
    def __init__(self, host='localhost', port=6379, db=0, ttl=3600):
        self.memory = {}
        self.ttl = ttl
        self.use_redis = False
        try:
            self.redis_client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
            self.redis_client.ping()
            self.use_redis = True
            print("[INFO] Working Memory: Redis backend active.")
        except Exception:
            print("[INFO] Working Memory: Local in-memory fallback active.")

    def write(self, key, value):
        self.memory[key] = value
        if self.use_redis:
            try:
                self.redis_client.setex(f"wm:{key}", self.ttl, json.dumps(value, default=str))
            except Exception:
                pass
        print(f"[STORED] '{key}' written to shared workspace.")

    def read(self, key):
        if self.use_redis:
            try:
                data = self.redis_client.get(f"wm:{key}")
                if data is not None:
                    return json.loads(data)
            except Exception:
                pass
        return self.memory.get(key)

    def update(self, key, value):
        current_val = self.read(key)
        if current_val is None:
            self.write(key, value)
            return
        if isinstance(current_val, list):
            if not isinstance(value, list):
                value = [value]
            for item in value:
                if item not in current_val:
                    current_val.append(item)
            updated_val = current_val
        elif isinstance(current_val, dict):
            if isinstance(value, dict):
                current_val.update(value)
            updated_val = current_val
        else:
            updated_val = value
        self.write(key, updated_val)

    def delete(self, key):
        if key in self.memory:
            del self.memory[key]
        if self.use_redis:
            try:
                self.redis_client.delete(f"wm:{key}")
            except Exception:
                pass

    def show_memory(self):
        if self.use_redis:
            try:
                redis_mem = {}
                for k in self.redis_client.keys("wm:*"):
                    val = self.redis_client.get(k)
                    if val:
                        redis_mem[k.replace("wm:", "")] = json.loads(val)
                return redis_mem
            except Exception:
                pass
        return self.memory