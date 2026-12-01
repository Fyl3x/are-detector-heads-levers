import torch 
from transformers import AutoModelForCausalLM,AutoTokenizer
device = "cuda"

# Importing the Model Using Transformers Library
model_path = "model/Qwen"
# config = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,attn_implementation="eager",local_files_only=True)

# Importing the Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
# GPU Use (CUDA)
model = model.to(device)
# Inference Mode 
model.eval()




#printing information related to the model
num_hidden_layers = model.config.num_hidden_layers
num_attention_heads =model.config.num_attention_heads
num_key_value_heads = model.config.num_key_value_heads
hidden_size = model.config.hidden_size
head_dim = hidden_size // num_attention_heads
param_count = sum(p.numel() for p in model.parameters())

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
input_ids = prompt["input_ids"]

# Greedily generate 


# Inference Torch Mode 
with torch.inference_mode():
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