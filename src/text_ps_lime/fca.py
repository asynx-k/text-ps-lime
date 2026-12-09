from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# =========== GALOIS OPERATORS ====================

def derive_objects(masks, attributes):
    return set(
        np.where(
            masks[:, list(attributes)].all(axis=1)
            )[0]
        )


def closure(masks, attributes):
    objects = masks[:, list(attributes)].all(axis=1)
    return set(np.where(masks[objects].all(axis=0))[0])


# =========== CONCEPTS ====================

def cbo(masks):
    concepts = []
    n_attributes = masks.shape[1]

    def enumerate_concepts(intent, start):
        concepts.append((frozenset(derive_objects(masks, intent)), frozenset(intent)))

        for j in range(start, n_attributes):
            if j in intent:
                continue

            candidate = closure(masks, intent | {j})

            if any(k in candidate and k not in intent for k in range(j)):
                continue

            enumerate_concepts(candidate, j + 1)

    enumerate_concepts(closure(masks, set()), 0)
    return concepts


# =========== LATTICE PLOT ====================

def format_set(items):
    items = sorted(items, key=str)

    if not items:
        return "<EMPTY SET>"

    return "{" + ", ".join(map(str, items)) + "}"


def format_extent(extent, max_items=15):
    extent = sorted(extent)

    if not extent:
        return "<EMPTY SET>"

    if max_items is None:
        return format_set(extent)

    result = format_set(extent[:max_items])

    if len(extent) > max_items:
        result += ", ..."

    return result


def lattice_positions(intents):
    order = sorted(range(len(intents)), key=lambda i: len(intents[i]))
    row_of = {}

    for i in order:
        rows_above = [row_of[j] for j in row_of if intents[j] < intents[i]]
        row_of[i] = max(rows_above) + 1 if rows_above else 0

    levels = defaultdict(list)

    for i in order:
        levels[row_of[i]].append(i)

    positions = {}

    for row, (_, indices) in enumerate(sorted(levels.items())):
        for column, i in enumerate(indices):
            positions[i] = (column - (len(indices) - 1) / 2, -row)

    return positions


def covering_edges(intents):
    edges = []

    for i, upper in enumerate(intents):
        for j, lower in enumerate(intents):
            if upper < lower and not any(upper < middle < lower for middle in intents):
                edges.append((i, j))

    return edges


CLASS_COLORS = {
    "pure negative": "salmon",
    "α-weak negative": "#f8cfc6",
    "pure positive": "lightgreen",
    "α-weak positive": "#d3f2d3",
    "mixed": "lightgrey",
    "no copies": "white",
}


def plot_concept_lattice(concepts, words, display_mode="words", max_extent_items=15, figsize=(19, 10),
                         pseudo_labels=None, alpha=1.0, hypotheses=None, counterfactuals=None, title="Concept Lattice"):
    intents = [intent for _, intent in concepts]
    positions = lattice_positions(intents)
    hypothesis_intents = set() if hypotheses is None else set(hypotheses.intent)

    counterfactual_intents = set()
    for deleted in counterfactuals or []:
        counterfactual_intents.add(frozenset(j for j, word in enumerate(words) if word not in deleted))

    fig, ax = plt.subplots(figsize=figsize)
    used_classes = set()

    for i, j in covering_edges(intents):
        (x1, y1), (x2, y2) = positions[i], positions[j]
        ax.plot([x1, x2], [y1, y2], color="gray", linewidth=1.2, zorder=1)

    for i, (extent, intent) in enumerate(concepts):
        intent_label = format_set([words[j] for j in intent]) if display_mode == "words" else format_set(intent)

        if pseudo_labels is None:
            label = f"Intent: {intent_label}\nExtent: {format_extent(extent, max_extent_items)}"
            color = "lightblue"
        else:
            negative, positive = np.bincount(pseudo_labels[sorted(extent)], minlength=2)
            total = negative + positive
            label = f"{intent_label}\nneg {negative} / pos {positive}"

            if total == 0:
                box_class = "no copies"
            elif positive == 0:
                box_class = "pure negative"
            elif negative == 0:
                box_class = "pure positive"
            elif alpha < 1 and negative / total >= alpha:
                box_class = "α-weak negative"
            elif alpha < 1 and positive / total >= alpha:
                box_class = "α-weak positive"
            else:
                box_class = "mixed"

            color = CLASS_COLORS[box_class]
            used_classes.add(box_class)

        if intent in hypothesis_intents:
            edgecolor, linewidth = "black", 2.5
        elif intent in counterfactual_intents:
            edgecolor, linewidth = "royalblue", 2.5
        else:
            edgecolor, linewidth = "0.3", 1

        ax.text(*positions[i], label, ha="center", va="center", fontsize=9, zorder=2,
                bbox=dict(boxstyle="round,pad=0.4", facecolor=color, edgecolor=edgecolor, linewidth=linewidth))

    handles, names = [], []
    for box_class, color in CLASS_COLORS.items():
        if box_class in used_classes:
            handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="0.3"))
            names.append(box_class)

    if hypothesis_intents:
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", linewidth=2.5))
        names.append("minimal hypothesis")

    if counterfactual_intents & set(intents):
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="royalblue", linewidth=2.5))
        names.append("left after a counterfactual deletion")

    if handles:
        ax.legend(handles, names, loc="lower right")

    ax.margins(x=0.15, y=0.15)
    ax.set_title(title)
    ax.axis("off")

    plt.tight_layout()
    plt.show()


# =========== CONCEPT SCORES ====================

def score_concepts(concepts, words, pseudo_labels, weights=None):
    rows = {}

    for concept_id, (extent, intent) in enumerate(concepts):
        if not extent:
            continue

        extent = sorted(extent)
        labels = pseudo_labels[extent]

        predicted_class = int(np.bincount(labels, minlength=2).argmax())
        in_class = labels == predicted_class
        class_support = int(in_class.sum())

        row = {
            "intent": intent,
            "words": [words[j] for j in sorted(intent)],
            "support": len(extent),
            "predicted_class": predicted_class,
            "class_support": class_support,
            "purity": class_support / len(extent),
        }

        if weights is not None:
            object_weights = weights[extent]
            row["weighted_support"] = object_weights[in_class].sum()
            row["weighted_purity"] = object_weights[in_class].sum() / object_weights.sum()

        rows[concept_id] = row

    return pd.DataFrame.from_dict(rows, orient="index")


# =========== HYPOTHESES ====================

def find_minimal_hypotheses(hypotheses):
    minimal = []

    for predicted_class in [0, 1]:
        class_intents = hypotheses.intent[hypotheses.predicted_class == predicted_class]

        for concept_id, intent in class_intents.items():
            has_smaller = False

            for other in class_intents:
                if other < intent:
                    has_smaller = True
                    break

            if not has_smaller:
                minimal.append(concept_id)

    return hypotheses.loc[minimal]


# =========== FCA CLASSIFICATION ====================

UNDETERMINED = -1
CONTRADICTORY = -2


def fca_predict(masks, hypotheses):
    predictions = np.full(len(masks), UNDETERMINED, dtype=int)

    for i, mask in enumerate(masks):
        matched_classes = set()

        for intent, predicted_class in zip(hypotheses.intent, hypotheses.predicted_class):
            if mask[sorted(intent)].all():
                matched_classes.add(predicted_class)

        if len(matched_classes) == 1:
            predictions[i] = matched_classes.pop()
        elif len(matched_classes) == 2:
            predictions[i] = CONTRADICTORY

    return predictions


def coverage_stats(pred, pseudo_labels, weights=None):
    covered = pred >= 0

    stats = {
        "coverage": np.mean(covered),
        "undetermined": np.mean(pred == UNDETERMINED),
        "contradictory": np.mean(pred == CONTRADICTORY),
        "positive_coverage": np.mean(covered[pseudo_labels == 1]) if np.any(pseudo_labels == 1) else 0,
        "negative_coverage": np.mean(covered[pseudo_labels == 0]) if np.any(pseudo_labels == 0) else 0,
        "covered_fidelity": np.mean(pseudo_labels[covered] == pred[covered]) if np.any(covered) else np.nan,
    }

    if weights is not None:
        stats["weighted_coverage"] = weights[covered].sum() / weights.sum()
        stats["covered_weighted_fidelity"] = (
            np.average(pseudo_labels[covered] == pred[covered], weights=weights[covered]) if np.any(covered) else np.nan
        )

    return stats
