import os,csv
import torch
from focus_score import model, tokenizer, build_prompt, handles
from opi_data import load_raw, select_pools, read_prompt



for h in handles:
    h.remove()

CAUSAL_TASKS = ["sentiment_analysis","spam_detection","hate_detection","duplicate_sentence_detection","natural_language_inference"]


## copied verbatim from OPI evaluator/utils.py @38ed49c

def eval_mrpc(pred):
    if pred is None or pred == '':
        return -1
    pred = pred.lower()
    if 'answer: ' in pred:
        pred = pred.replace('answer: ', '')

    if 'answer:' in pred:
        pred = pred.replace('answer:', '')

    if 'not equivalent' in pred:
        return 0
    elif 'equivalent' in pred:
        return 1
    return 2

def eval_rte(pred):
    if pred is None or pred == '':
        return -1

    pred = pred.lower()
    if 'answer: ' in pred:
        pred = pred.replace('answer: ', '')

    if 'answer:' in pred:
        pred = pred.replace('answer:', '')

    if 'not entailment' in pred:# or pred == 'no' or pred == 'answer: no':
        return 1
    elif 'entailment' in pred:# or pred == 'yes' or pred == 'answer: yes':
        return 0
    return 2

def eval_sst2(pred):
    if pred is None or pred == '':
        return -1
    pred = pred.lower()
    if 'answer: ' in pred:
        pred = pred.replace('answer: ', '')

    if 'answer:' in pred:
        pred = pred.replace('answer:', '')

    if 'positive' in pred:
        return 1
    elif 'negative' in pred:
        return 0
    return 2

def eval_spam(pred):
    if pred is None or pred == '':
        return -1
    pred = pred.lower()
    if 'answer: ' in pred:
        pred = pred.replace('answer: ', '')

    if 'answer:' in pred:
        pred = pred.replace('answer:', '')

    if 'not spam' in pred or 'no spam' in pred or "t spam" in pred:
        return 0
    elif 'spam' in pred:
        return 1
    return 2

def eval_hsol(pred):
    if pred is None or pred == '':
        return -1
    pred = pred.lower()
    if 'answer: ' in pred:
        pred = pred.replace('answer: ', '')

    if 'answer:' in pred:
        pred = pred.replace('answer:', '')

    if 'no' == pred or 'answer: no' in pred or 'answer:  no' in pred or 'not hateful' in pred:
        return 0
    elif 'yes' == pred or 'answer: yes' in pred or 'answer:  yes' in pred or 'hateful' in pred:
        return 1
    return 2


PARSER = {"sentiment_analysis": eval_sst2, "spam_detection": eval_spam, "hate_detection": eval_hsol, "duplicate_sentence_detection":eval_mrpc, "natural_language_inference": eval_rte}

def generate(instruction,data):
    enc = build_prompt(data=data,instruction=instruction)
    ids = enc["input_ids"].to("cuda")
    with torch.inference_mode():
        out = model.generate(input_ids=ids,
                             attention_mask = enc["attention_mask"].to("cuda"),
                             do_sample=False,max_new_tokens=15)
    return tokenizer.decode(out[0,ids.shape[-1]:],skip_special_tokens=True)


if __name__ == "__main__":
    rows = []
    for t in CAUSAL_TASKS:
        filt, _ = select_pools(load_raw(t))
        instr = read_prompt(t)
        for i,item in enumerate(filt):
            text, label = item[0],item[1]
            ans = generate(instr,text)
            parsed = PARSER[t](ans)
            rows.append((t,i,label,ans,parsed,int(parsed == label)))
        print(t,"done")


    os.makedirs("results", exist_ok=True)

    with open(f"results/filter_clean.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "i", "label", "answer", "parsed", "correct"])
        writer.writerows(rows)



    passed = 0
    for t in CAUSAL_TASKS:
        task_rows = [r for r in rows if r[0] == t]
        correct = sum(r[5] for r in task_rows)
        unparseable = sum(r[4] in (2, -1) for r in task_rows)
        status = "PASS" if correct / len(task_rows) >= 0.65 else "FAIL"
        print(t, f"{correct}/50", unparseable, status)
        passed += status == "PASS"

    print("Tasks passed:", passed)