from itertools import combinations

import numpy as np


def mean_pairwise_jaccard(sets):
    scores = []

    for a, b in combinations(sets, 2):
        union = a | b
        scores.append(len(a & b) / len(union) if union else 1.0)

    return float(np.mean(scores))


def mean_pairwise_spearman(weights_table):
    correlations = weights_table.corr(method="spearman").to_numpy()
    upper = correlations[np.triu_indices_from(correlations, k=1)]

    return float(np.nanmean(upper))
