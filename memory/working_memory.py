class WorkingMemory:

    def __init__(self):
        self.memory = {}

    # -------------------------
    # Write New Data
    # -------------------------
    def write(self, key, value):
        self.memory[key] = value
        print(f"\n✅ '{key}' stored successfully.")

    # -------------------------
    # Read Data
    # -------------------------
    def read(self, key):
        return self.memory.get(key)

    # -------------------------
    # Update Existing Data
    # -------------------------
    def update(self, key, value):

        print("\n===================================")
        print("MEMORY UPDATE")
        print("===================================")

        print("\nBefore Update:")
        print(self.memory)

        if key not in self.memory:
            print(f"\n'{key}' not found.")
            self.memory[key] = value

        else:

            # List
            if isinstance(self.memory[key], list):

                for item in value:
                    if item not in self.memory[key]:
                        self.memory[key].append(item)

            # Dictionary
            elif isinstance(self.memory[key], dict):

                self.memory[key].update(value)

            # Other Data
            else:
                self.memory[key] = value

        print("\nAfter Update:")
        print(self.memory)

        print(f"\n✅ '{key}' updated successfully.")

    # -------------------------
    # Delete Data
    # -------------------------
    def delete(self, key):

        if key in self.memory:

            del self.memory[key]

            print(f"\n❌ '{key}' deleted successfully.")

        else:

            print("\nKey not found.")

    # -------------------------
    # Display Memory
    # -------------------------
    def show_memory(self):

        return self.memory