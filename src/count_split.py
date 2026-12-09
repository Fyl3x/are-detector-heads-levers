from opi_data import load_raw, KEPT_TASKS
from collections import Counter

for t in KEPT_TASKS:
    counts = Counter(x[1] for x in load_raw(t))
    guard = min(counts.values()) - 35
    print(t,counts,guard)
    if guard >= 56:
        print("PASS")
    else:
        print("FAIL")