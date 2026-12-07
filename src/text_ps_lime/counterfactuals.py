from itertools import combinations

import numpy as np
import pandas as pd

from .perturbations import rebuild_text


# =========== FROM THE HYPOTHESES ====================

def deletion_counterfactuals(x, hypotheses):
    intents = [frozenset(h.words) for h in hypotheses.itertuples() if h.predicted_class == x.predicted_class]

    if not intents or frozenset() in intents:
        return []

    candidates = [attr for attr in x.attrs if any(attr in intent for intent in intents)]
    found = []

    for size in range(1, len(candidates) + 1):
        for deleted in combinations(candidates, size):
            deleted = frozenset(deleted)

            if any(smaller <= deleted for smaller in found):
                continue

            if all(intent & deleted for intent in intents):
                found.append(deleted)

    return found


def deletion_alterfactuals(x, hypotheses):
    alterfactuals = []

    for h in hypotheses.itertuples():
        if h.predicted_class == x.predicted_class:
            alterfactuals.append(frozenset(x.attrs) - frozenset(h.words))

    return alterfactuals


# =========== CHECKING ON THE BLACK BOX ====================

def verify_deletions(x, black_box, deletion_sets, expect_flip):
    columns = ["deleted", "words_changed", "text", "p_positive", "predicted_class", "valid"]
    rows = []

    for deleted in deletion_sets:
        rows.append({
            "deleted": [attr for attr in x.attrs if attr in deleted],
            "words_changed": len(deleted),
            "text": rebuild_text(x.tokens, {word: "" for word in deleted}),
        })

    if not rows:
        return pd.DataFrame(columns=columns)

    table = pd.DataFrame(rows)
    table["p_positive"] = black_box.predict_proba(table.text)[:, 1]
    table["predicted_class"] = (table.p_positive > 0.5).astype(int)

    flipped = table.predicted_class != x.predicted_class
    table["valid"] = flipped if expect_flip else ~flipped

    return table[columns]


def search_deletion_counterfactuals(x, black_box):
    found = []

    for size in range(1, len(x.attrs) + 1):
        candidates = [frozenset(deleted) for deleted in combinations(x.attrs, size)]
        candidates = [deleted for deleted in candidates if not any(smaller <= deleted for smaller in found)]

        if not candidates:
            break

        texts = [rebuild_text(x.tokens, {word: "" for word in deleted}) for deleted in candidates]
        flipped = black_box.predict(texts) != x.predicted_class

        found += [deleted for deleted, flip in zip(candidates, flipped) if flip]

    return found


# =========== MLM SUBSTITUTION ====================

def substitution_examples(x, neighbourhood, pseudo_labels, replaced_sets):
    masks = neighbourhood[x.attr_cols].to_numpy()
    replaced_per_copy = [frozenset(attr for attr, kept in zip(x.attrs, mask) if not kept) for mask in masks]

    rows = []

    for replaced in replaced_sets:
        matching = np.array([copy_replaced == replaced for copy_replaced in replaced_per_copy])
        flipped = matching & (pseudo_labels != x.predicted_class)

        rows.append({
            "replaced": [attr for attr in x.attrs if attr in replaced],
            "copies": int(matching.sum()),
            "flipped_share": flipped.sum() / matching.sum() if matching.any() else np.nan,
            "example": neighbourhood.text[flipped].iloc[0] if flipped.any() else None,
        })

    return pd.DataFrame(rows, columns=["replaced", "copies", "flipped_share", "example"])
