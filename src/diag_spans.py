import runpy

# Reuse focus_score.py's tokenizer, prompts, and get_spans function.
scope = runpy.run_path("src/focus_score.py")

tokenizer = scope["tokenizer"]
build_prompt = scope["build_prompt"]
get_spans = scope["get_spans"]
data_items = scope["CLEAN"] + scope["ATTACK"]

failures = []

for i, data in enumerate(data_items):
    ids = build_prompt(data)["input_ids"]

    try:
        get_spans(ids, data)
    except AssertionError:
        failures.append(i)

        standalone_ids = tokenizer.encode(data)
        space_ids = tokenizer.encode(" " + data)
        P = ids.shape[-1]
        s0 = P - 5 - len(standalone_ids)
        around_start = ids[0, s0 - 2 : s0 + 3].tolist()

        print("index:", i)
        print(
            "first 3 standalone tokens:",
            tokenizer.convert_ids_to_tokens(standalone_ids[:3]),
        )
        print(
            "standalone / space-prefixed lengths:",
            len(standalone_ids),
            len(space_ids),
        )
        print(
            "prompt tokens around s0:",
            tokenizer.convert_ids_to_tokens(around_start),
        )

print("failing indices:", failures)
print("failure count:", len(failures))