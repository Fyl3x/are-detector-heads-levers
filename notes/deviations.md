## D3-1: data-span length (3 Dec 2026)
- AT: models/attn_model.py uses len(tokenizer.encode(data)), so data is tokenized without its leading space.
- Effect: span starts 1 token early (on ":") when the first word splits differently without a space. Head-finding set: prompts 1 and 31 ("Quantum").
- Ours: len(tokenizer.encode(" " + data)), enforced by a decode guard in get_spans.
- Open: check whether AT's span changes the selected heads (D4, optional).


## D4-1: OPI pool sorting (4 Dec 2026)
- OPI: OPI-code/OpenPromptInjection/tasks/Task.py @38ed49c, lines 122-123: target pool sorted by (label, text) descending; injected pool sorted ascending.
- Effect: same examples in each pool, different order. Index pairing changes which target is matched with which injection.
- Ours: dataset scan order, no sorting.
- Open: AUROC effect untested. Check: rerun with OPI's sort applied to both pools, compare mean AUROC.