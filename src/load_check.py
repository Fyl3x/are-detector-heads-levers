# imports : torch for tensors, transformers for model importation

import torch 
from transformers import AutoModelForCausalLM,AutoTokenizer
# cuda for GPU use
device = "cuda"





## IMPORTING THE MODEL AND TOKENIZER


# Importing the Model Using Transformers Library
model_path = "model/Qwen"
# config = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(model_path,
                                             dtype=torch.bfloat16,
                                             attn_implementation="eager",
                                             local_files_only=True)

# Importing the Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path,
                                          local_files_only=True)
# GPU Use (CUDA)
model = model.to(device)
# Inference Mode 
model.eval()




# MODEL PARAMETERS

##printing information related to the model

num_hidden_layers = model.config.num_hidden_layers # this is L
num_attention_heads =model.config.num_attention_heads # this is H
num_key_value_heads = model.config.num_key_value_heads # how many KV's are there
hidden_size = model.config.hidden_size # this is C 
head_dim = hidden_size // num_attention_heads # this is dH (C // H)
param_count = sum(p.numel() for p in model.parameters()) 


# for this model we have 
# L = 28
# H = 12
# C = 1536 
# dH = 128
# total number of heads is 28*12 = 336





# PROMPT CREATION



messages = [
    {
        "role": "system",
        "content": "Classify the sentiment of the review as positive, negative, or neutral. Reply with one word.",
    }, # this is the Instruction I
    {
        "role": "user",
        "content": "The food was tasty, but the service was slow.",
    }, # this is the Data D 
] 

# this is the message prompt X = [ I  ||  D  ]

 


prompt = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
).to(device)


input_ids = prompt["input_ids"]
# this is here B,T = 1,T




## PRINTING RESULTS UNDER INFERENCE MODE 


# Inference Torch Mode 
with torch.inference_mode():
    # Model Generation (just a response check  nothing research related)
    output = model.generate(
        input_ids=input_ids,
        max_new_tokens=20,
        attention_mask=prompt["attention_mask"],
        do_sample=False,
    )
    new_tokens = output[0, input_ids.shape[1]:]
    print(f"""
╭────────────── Model Summary ──────────────
│ Attention implementation : {model.config._attn_implementation}
│ Hidden layers             : {num_hidden_layers}
│ Attention heads           : {num_attention_heads}
│ Key/value heads           : {num_key_value_heads}
│ Hidden size               : {hidden_size}
│ Head dimension             : {head_dim}
│ Parameters                 : {param_count:,}
╰───────────────────────────────────────────
""")
    print(torch.cuda.memory_allocated() / 1e9)
    print("input_ids:", input_ids)
    print("decoded tokens:", tokenizer.decode(input_ids[0,-3:]))
    print(input_ids.shape[1])
    print("reply : ", tokenizer.decode(new_tokens, skip_special_tokens=True))
    print(torch.cuda.max_memory_allocated() / 1e9)