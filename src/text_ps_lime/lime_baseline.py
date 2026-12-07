import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.model_selection import LeaveOneOut

KERNEL_WIDTH = 0.25
RIDGE_ALPHA = 1.0


# =========== PROXIMITY WEIGHTS ====================

def lime_weights(masks, kernel_width=KERNEL_WIDTH):
    distances = cosine_distances(masks, np.ones((1, masks.shape[1]))).ravel()
    weights = np.exp(-distances**2 / (2 * kernel_width**2))

    return distances, weights


# =========== LEAVE-ONE-OUT FIDELITY ====================

def loo_fidelity(masks, p_positive, pseudo_labels, weights, alpha=RIDGE_ALPHA):
    loo_p_positive = np.zeros(len(masks))
    loo_baseline_pred = np.zeros(len(masks), dtype=int)

    for train_idx, test_idx in LeaveOneOut().split(masks):
        model = Ridge(alpha=alpha)
        model.fit(masks[train_idx], p_positive[train_idx], sample_weight=weights[train_idx])
        loo_p_positive[test_idx] = model.predict(masks[test_idx])

        loo_baseline_pred[test_idx] = np.bincount(pseudo_labels[train_idx], minlength=2).argmax()

    loo_pred = (loo_p_positive >= 0.5).astype(int)

    return {
        "fidelity": accuracy_score(pseudo_labels, loo_pred),
        "weighted_fidelity": accuracy_score(pseudo_labels, loo_pred, sample_weight=weights),
        "local_r2": r2_score(p_positive, loo_p_positive, sample_weight=weights),
        "majority_baseline": accuracy_score(pseudo_labels, loo_baseline_pred),
    }
