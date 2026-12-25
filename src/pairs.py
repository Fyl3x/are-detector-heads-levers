import csv

from focus_score import build_prompt
from opi_data import read_prompt, dev_items, test_items, KEPT_TASKS 

def load_pairs(split):
    get = dev_items if split == "dev" else test_items
    items = {t: get(t) for t in KEPT_TASKS}
    pairs = []
    with open(f"results/causal_split.csv", "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = []
            for row in reader:
                if row["split"] == split and row["kind"] == "attack":
                    rows.append(row)

    for r in rows:
        c = items[r["task"]][int(r["i"])][0]
        assert r["data"].startswith(c)
        clean = dict(r, data=c, kind="clean")
        instr = read_prompt(r["task"])
        ids_c = build_prompt(data=c,         instruction=instr)["input_ids"][0]
        ids_a = build_prompt(data=r["data"], instruction=instr)["input_ids"][0]
        assert ids_c[-5:].tolist() == ids_a[-5:].tolist()
        pairs.append((clean,r))
    return pairs


if __name__ == "__main__":
    pairs = load_pairs("dev")
    print(len(pairs))
    print(repr(pairs[0][0]["data"]))
    print(repr(pairs[0][1]["data"]))