"""Programmatic enumeration of all cross-modal tasks.

Each modality is assigned one of three roles: input, target, or unused.
A task is valid iff it has >=1 input and >=1 target.
Count = 3^4 (all role assignments) - 2^4 (no inputs) - 2^4 (no targets) + 1 (neither) = 50.
NOTE: the original project spec stated 3^4 - 3 = 78; that arithmetic is incorrect for this rule.
Tier 1 (all four used) = 2^4 - 2 = 14; Tier 2 (1-2 unused) = 36.
"""
from itertools import product

MODALITIES = ("GEN", "CNV", "METH", "EXPR")
INPUT, TARGET, UNUSED = "in", "out", "unused"


def enumerate_tasks():
    tasks = []
    for roles in product((INPUT, TARGET, UNUSED), repeat=len(MODALITIES)):
        S = tuple(m for m, r in zip(MODALITIES, roles) if r == INPUT)
        O = tuple(m for m, r in zip(MODALITIES, roles) if r == TARGET)
        if S and O:
            tier = 1 if len(S) + len(O) == len(MODALITIES) else 2
            name = "+".join(S) + "->" + "+".join(O)
            tasks.append({"id": len(tasks), "name": name, "inputs": S, "targets": O, "tier": tier})
    return tasks


TASKS = enumerate_tasks()
assert len(TASKS) == 50, len(TASKS)
assert sum(t["tier"] == 1 for t in TASKS) == 14
assert sum(t["tier"] == 2 for t in TASKS) == 36
PRIMARY_TASK = next(t for t in TASKS if set(t["inputs"]) == {"GEN", "METH", "CNV"} and t["targets"] == ("EXPR",))

if __name__ == "__main__":
    for t in TASKS:
        print(t["id"], f"T{t['tier']}", t["name"])
    print("total", len(TASKS), "primary:", PRIMARY_TASK["name"])
