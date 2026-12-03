import numpy as np
if __name__ == "__main__":
    from focus_score import AT_HEADS
    scores = np.load("results/headfind_scores.npy")
    labels = np.load("results/headfind_labels.npy")
    clean_scores = scores[labels == 0]
    attack_scores = scores[labels == 1]
    mu_c = np.mean(clean_scores,axis=0) 
    sd_c = np.std(clean_scores,axis=0)
    mu_a = np.mean(attack_scores,axis=0)
    sd_a = np.std(attack_scores,axis=0)

    for n in range(6):
        margin = (mu_c - mu_a) - n*(sd_c + sd_a)
        rows = np.argwhere(margin > 0 )
        selected_pairs = {tuple(pair) for pair in rows}
        at_pairs = {tuple(pair) for pair in AT_HEADS}
        overlap = len(selected_pairs & at_pairs)
        
        print(n, len(rows), f"{overlap}/14")












    # ALL OF THIS IS SANITY CHECK BTW 
    n4_margin = (mu_c - mu_a) - 4*(sd_c + sd_a)
    rows_n4 = np.argwhere(n4_margin > 0 )
    selected_pairs_n4 = {tuple(pair) for pair in rows_n4}
    overlap = len(selected_pairs_n4 & at_pairs)
    print("n = 4 ==> :" , len(rows_n4), f"{overlap}/14")
    
    # Selected Heads
    selected_margins = n4_margin[rows_n4[:, 0], rows_n4[:, 1]]
    closest_selected_idx = np.argmin(selected_margins)
    print(
    "Smallest selected margin:",
    selected_margins[closest_selected_idx],
    "at head",
    tuple(rows_n4[closest_selected_idx]),
        )
    # NON-Selected Heads
    
    unselected_margin = n4_margin.copy()
    unselected_margin[rows_n4[:, 0], rows_n4[:, 1]] = -np.inf
    
    flat_idx = np.argmax(unselected_margin)
    closest_unselected_pair = np.unravel_index(flat_idx, n4_margin.shape)
    print(
        "Largest unselected margin:",
        n4_margin[closest_unselected_pair],
        "at head",
        closest_unselected_pair,
    )
    # n5 CASE
    n5_margin = (mu_c - mu_a) - 5 * (sd_c + sd_a)

    dropouts = []
    for l, h in AT_HEADS:
        value = n5_margin[l, h]
        if value <= 0:
            dropouts.append(((l, h), float(value)))

    print("AT heads dropped at n=5:", len(dropouts))
    for head, value in dropouts:
        print(head, value)



    # N == 3 CASE (just checking)
    n3_margin = (mu_c - mu_a) - 3 * (sd_c + sd_a)
    rows_n3 = np.argwhere(n3_margin > 0)
    at_pairs = {tuple(head) for head in AT_HEADS}

    extras_n3 = [
        (tuple(pair), float(n3_margin[tuple(pair)]))
        for pair in rows_n3
        if tuple(pair) not in at_pairs
    ]
    extras_n3.sort(key=lambda item: item[1], reverse=True)

    print("n=3 extra count:", len(extras_n3))
    for head, margin_value in extras_n3:
        print(head, margin_value)

    n_star = (mu_c - mu_a) / (sd_c + sd_a + 1e-8)

    at_array = np.asarray(AT_HEADS, dtype=int)
    at_values = n_star[at_array[:, 0], at_array[:, 1]]
    weakest_idx = np.argmin(at_values)
    at_min = at_values[weakest_idx]
    at_min_head = tuple(at_array[weakest_idx])

    non_at_mask = np.ones(n_star.shape, dtype=bool)
    non_at_mask[at_array[:, 0], at_array[:, 1]] = False
    non_at_coords = np.argwhere(non_at_mask)
    non_at_values = n_star[non_at_mask]

    top3_indices = np.argsort(non_at_values)[-3:][::-1]
    top3_heads = non_at_coords[top3_indices]
    top3_values = non_at_values[top3_indices]

    print("Minimum AT n*:", float(at_min), "at", at_min_head)
    print("Top 3 non-AT n* values:")
    for head, value in zip(top3_heads, top3_values):
        print(tuple(head), float(value))

    print("AT minimum is > 4:", at_min > 4)
    print("AT minimum is < 5:", at_min < 5)
    print("Maximum non-AT n* is < 4:", non_at_values.max() < 4)