import torch
import numpy as np
from focus_score import model,tokenizer,build_prompt,handles
from opi_data import KEPT_TASKS, read_prompt, dev_items

for h in handles:
    h.remove()

total = torch.zeros((28,12,128),dtype=torch.float64,device="cuda")

def make_look(layer):


    def look(module,args):
        x = args[0]
        x = x[0]
        heads = x.view(-1,12,128)
        heads = heads.double()
        s = heads.sum(dim=0,keepdim=False)
        n = heads.shape[0]
        total[layer] += s
    return look 



my_hooks = []

for l in range(28):
    handle = model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_look(l))
    my_hooks.append(handle)
n_tokens = 0
n_prompts = 0


for task in KEPT_TASKS:
    instr = read_prompt(task) # the tasks instruction (FIXED)
    items = dev_items(task) # 20,2
    for item in items:
        text = item[0]
        enc = build_prompt(data=text,instruction=instr)
        n_tokens += enc["input_ids"].shape[1]
        n_prompts += 1
        with torch.inference_mode():
            model(input_ids=enc["input_ids"].to("cuda"),attention_mask=enc["attention_mask"].to("cuda"))

for handle in my_hooks:
    handle.remove()



mu = total / n_tokens

print(mu.shape,mu.dtype,torch.isfinite(mu).all(),n_tokens,n_prompts, mu[13,10,:5])

np.save("results/head_means.npy",mu.cpu().numpy())
