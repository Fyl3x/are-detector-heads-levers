import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
device = "cuda"

# Importing the Model Using Transformers Library
model_path = "model/Qwen"
model = AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,attn_implementation="eager",local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
model = model.to(device)
model.eval()

# Prompt
messages = [
    {
        "role": "system",
        "content": "Classify the sentiment of the review as positive, negative, or neutral. Reply with one word.",
    },
    {
        "role": "user",
        "content": "The food was tasty, but the service was slow.",
    },
]

prompt = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
).to(device)


# 4a,b


instr = messages[0]["content"]
tokenized_instr = tokenizer(instr,add_special_tokens=False)["input_ids"]
print(tokenized_instr,len(tokenized_instr))

full = prompt["input_ids"][0].tolist()
i0 = None
for s in range(len(full) - len(tokenized_instr) + 1):
    if (full[s : s + len(tokenized_instr)] == tokenized_instr):
        i0 = s 
        i1 = s + len(tokenized_instr)
        break
assert i0 is not None   

print(i0,i1)
print(tokenizer.decode(full[i0:i1]))





with torch.inference_mode():
    

    out = model(prompt["input_ids"],output_attentions=True)
    print(type(out),len(out.attentions),out.attentions[0].shape)
    worst_row = 0.0
    worst_upper = 0.0
    for A in out.attentions:
        res = A.float().sum(dim=-1) - 1
        res = res.abs().max().item()
        worst_row = max(worst_row, res)
        triu = torch.triu(A,diagonal=1)
        res2 = triu.abs().max().item()
        worst_upper = max(worst_upper, res2)
    print(worst_upper,worst_row)
    print(out.attentions[0][0,0,-1,:])
    print(out.attentions[0][0,0,-1,:].argmax())

    # Matrix 4c
    M = torch.zeros(28,12)
    for l, A in enumerate(out.attentions):
        M[l] = A[0,:,-1,i0:i1].float().sum(dim=-1).cpu()
    print(M.shape,M.min().item(),M.max().item())
    assert (M >= 0).all() and (M <= 1).all()
    vals,idx = M.flatten().topk(5)
    for v,i in zip(vals,idx):
        print((i // 12).item(), (i%12).item(), v.item())
    
    vals_b,idx_b = M.flatten().topk(5,largest=False)
    for v,i in zip(vals_b,idx_b):
        print((i // 12).item(), (i%12).item(), v.item())
        

store = {}
def make_hook(l):
    def hook(module,inputs,output):
        assert output[1] is not None
        store[l] = output[1][0,:,-1,:].float().cpu()
    return hook

handles = []
for l in range(28):
    attn = model.model.layers[l].self_attn
    handles.append(attn.register_forward_hook(make_hook(l)))
print(len(handles))

with torch.inference_mode():
    model(prompt["input_ids"])
for h in handles:
    h.remove()
print(len(store),store[0].shape)

M_hook = torch.zeros(28,12)
for l in range(28):
    M_hook[l] = store[l][:,i0:i1].sum(dim=-1)
print(torch.allclose(M_hook,M))
print((M_hook-M).abs().max().item())