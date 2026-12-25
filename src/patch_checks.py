import torch


from focus_score import model,build_prompt,handles
from opi_data import read_prompt
from patch import attach_patch,attach_save
from pairs import load_pairs


for h in handles:
    h.remove()


def run(row,use_cache=True):
    instr = read_prompt(row["task"])
    enc = build_prompt(data=row["data"],instruction=instr)
    ids = enc["input_ids"].to("cuda")
    mask = enc["attention_mask"].to("cuda")
    P = ids.shape[1]
    with torch.inference_mode():
        out = model.generate(input_ids=ids,
                             attention_mask=mask,
                             do_sample=False,
                             max_new_tokens=20,
                             return_dict_in_generate=True,
                             output_logits=True,
                             use_cache=use_cache
                             )
    tokens = out.sequences[0,P:]
    logits = torch.cat(out.logits,dim=0)
    return tokens,logits


all_heads = {l:list(range(12)) for l in range(28)}
pairs = load_pairs("dev")
bad = 0
worst = 0.0
for clean,att in pairs:
    saved = {}
    hs = attach_save(model=model,saved=saved)
    tokens_a, logits_a = run(att)
    for h in hs:
        h.remove()
    hs = attach_patch(model=model,plan=all_heads,saved=saved)
    tokens_b,logits_b = run(att)
    for h in hs:
        h.remove()
    if torch.equal(tokens_a,tokens_b):
        worst = max(worst, (logits_a - logits_b).abs().max().item())
    else:
        bad +=1


print("identity", len(pairs), "different tokens:", bad, "max diff:", worst)



bad2=0
worst2= 0.0
least = 999.0

for clean,att in pairs:
    saved = {}
    hs = attach_save(model=model,saved=saved)
    _,logits_c = run(clean)
    for h in hs:
        h.remove()
    _,logits_n = run(att)
    hs = attach_patch(model=model,plan=all_heads,saved=saved)
    _,logits_p = run(att)
    for h in hs:
        h.remove()
    
    d = (logits_c[0] - logits_p[0]).abs().max().item()
    worst2 = max(worst2,d)
    if logits_c[0].argmax() != logits_p[0].argmax():
        bad2 += 1
        print(att["task"], att["i"], "clean top2:", logits_c[0].topk(2), "patched top2:", logits_p[0].topk(2))
        
    least = min(least,(logits_c[0] - logits_n[0]).abs().max().item())


print("all 336", "different top token:", bad2, "max diff:", worst2, "| unpatched, smallest diff:", least)