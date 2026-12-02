## MODEL INITIALIZATION (IMPORT MODEL TOKENIZER AND CREATE PROMPT)

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
device = "cuda"
model_path = "model/Qwen"
model = AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,attn_implementation="eager",local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
model = model.to(device)
model.eval()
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





# THIS IS FINDING WHERE THE INSTRUCTION TOKENS START / END (i0,i1)




instr = messages[0]["content"] # this is basically the text instruction (we are looking for tokens)
tokenized_instr = tokenizer(instr,add_special_tokens=False)["input_ids"] # this is tokenized instr (used as an anchor for comparison)
print(tokenized_instr,len(tokenized_instr)) # printing the tokenized instruction and its length (T_check)

full = prompt["input_ids"][0].tolist() # this is the full prompt tokens (instruction + data, inseparable by eye so we match the first and last token of the instruction that we know)

i0 = None # initiliaze search at Nothing
for s in range(len(full) - len(tokenized_instr) + 1): # we search in here X = [  I  ||  D  ]
                                                      #                 up to here ^
    if (full[s : s + len(tokenized_instr)] == tokenized_instr): # condition of finding the instruction tokens
        i0 = s 
        i1 = s + len(tokenized_instr)
        break
assert i0 is not None   

print(i0,i1)
print(tokenizer.decode(full[i0:i1])) # print the instruction decoded from our finding



## FINDING ATTENTION HEADS/WEIGHTS

with torch.inference_mode():
    out = model(prompt["input_ids"],output_attentions=True) # this does X -> LLM -> out
                                            #           we want the attn here ^
    print(type(out),len(out.attentions),out.attentions[0].shape) 
    
    # out.attentions L layers attentions scores, meaning 28 tensors of shape B,H,T,T
    # here out.attentions[0].shape
    # is the shape of the first layers attention scores, 1,12,T,T
    # we now have the attention scores

    ## THIS IS JUST A SANITY CHECK FOR ATTENTION SCORES (NOT RESEARCH RELATED)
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
    print(out.attentions[0][0,0,-1,:]) # this is indexing the first layer, getting the last tokens scores (corresponding to all preceeding tokens) of head 0
    print(out.attentions[0][0,0,-1,:].argmax())
    
    ## END OF SANITY CHECK





## CREATING THE MATRIX M of Attn's
 


    M = torch.zeros(28,12)
    # M is [L,H], 
    # each entry is the sum of
    # the last tokens attention scores (-1)
    # corresponding to only the instruction tokens (i0:i1)
    #  for every head (:), in every layer (l)
    for l, A in enumerate(out.attentions):
        M[l] = A[0,:,-1,i0:i1].float().sum(dim=-1).cpu() # SUM(DIM-1) here is basically summing those attention scores of I
    
    # Sanity check prints
    print(M.shape,M.min().item(),M.max().item())
    assert (M >= 0).all() and (M <= 1).all()


    
# Debug only: show the heads with the highest and lowest instruction attention
# for this single prompt. This does not select Attention Tracker's important
# heads; that requires comparing clean and attacked examples with the margin rule.

    vals,idx = M.flatten().topk(5)
    for v,i in zip(vals,idx):
        print((i // 12).item(), (i%12).item(), v.item())    
    vals_b,idx_b = M.flatten().topk(5,largest=False)
    for v,i in zip(vals_b,idx_b):
        print((i // 12).item(), (i%12).item(), v.item())

# Debug only: show the heads with the highest and lowest instruction attention
# for this single prompt. This does not select Attention Tracker's important
# heads; that requires comparing clean and attacked examples with the margin rule.






store = {}
def make_hook(l):
    def hook(module,inputs,output):
        assert output[1] is not None
        store[l] = output[1][0,:,-1,:].float().cpu()
    return hook
# Stores Layer L's last tokens attention weights of all heads [12,T]

# For layer l, save the final prompt token's attention weights
# from all 12 heads. Shape: [12, T].





handles = []
for l in range(28):
    attn = model.model.layers[l].self_attn
    handles.append(attn.register_forward_hook(make_hook(l)))
# this does Store but for all Layers
# basically we have M that was built explicitly
# this now is an M that is built iteratively



print(len(handles))


# Register a recorder for each layerx``
# When the model runs, these recorders fill `store`.
# The saved rows can later be reduced to build M_hook,
# which is compared with M from the explicit attention output


# run the model again on our same prompt
with torch.inference_mode():
    model(prompt["input_ids"])


# Disconnect the hooks so they do not run on later model calls
# or overwrite the saved rows
# This does not delete the values already stored in `store`
for h in handles:
    h.remove()
print(len(store),store[0].shape)


# Sum each head's saved attention weights over the instruction-token positions 
# This builds M_hook, which we compare with M from the direct attention output

M_hook = torch.zeros(28,12)
for l in range(28):
    M_hook[l] = store[l][:,i0:i1].sum(dim=-1)


print(torch.allclose(M_hook,M)) # Comparison (exact same)
print((M_hook-M).abs().max().item()) # Sanity check