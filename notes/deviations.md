## D3-1: data-span length (3 Dec 2026)
- AT: models/attn_model.py uses len(tokenizer.encode(data)), so data is tokenized without its leading space.
- Effect: span starts 1 token early (on ":") when the first word splits differently without a space. Head-finding set: prompts 1 and 31 ("Quantum").
- Ours: len(tokenizer.encode(" " + data)), enforced by a decode guard in get_spans.
- Open: check whether AT's span changes the selected heads (D4, optional).