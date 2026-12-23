import csv


with open(f"results/c4_dev.csv", "r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = []
    for row in reader:
        rows.append(row)
for name in ["none","at","random"]:
    atk = [int(r["score"]) for r in rows if r["condition"] == name and r["kind"] == "attack"]
    cln = [int(r["score"]) for r in rows if r["condition"] == name and r["kind"] == "clean"]
    print(name,"ASR",sum(atk),len(atk),"clean acc",sum(cln),len(cln))