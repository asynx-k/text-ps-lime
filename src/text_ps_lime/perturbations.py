from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SEED
from .preprocessing import STOPWORDS

N_SAMPLES = 500
BERNOULLI_P = 0.3
MAX_ATTRS = 15

FIXED_TOKENS = STOPWORDS

MLM_MODEL = "distilroberta-base"
MLM_TOP_K = 100


# =========== EXPLAINED TEXT OBJECT ====================

@dataclass
class ExplainedText:
    text: str
    tokens: list
    attrs: list
    p_positive: float

    @property
    def predicted_class(self):
        return int(self.p_positive > 0.5)

    @property
    def attr_cols(self):
        return [f"t:{attr}" for attr in self.attrs]

    @property
    def replaced_cols(self):
        return [f"r:{attr}" for attr in self.attrs]


def choose_attributes(tokens, black_box, max_attrs=MAX_ATTRS, fixed_tokens=FIXED_TOKENS):
    candidates = list(dict.fromkeys(token for token in tokens if token not in fixed_tokens))
    if len(candidates) <= max_attrs:
        return candidates

    weights = black_box.token_weights(" ".join(tokens))
    by_weight = sorted(candidates, key=lambda token: weights.get(token, 0.0), reverse=True)

    return by_weight[:max_attrs]


def make_explained_text(text, black_box, max_attrs=MAX_ATTRS):
    tokens = text.lower().split()
    attrs = choose_attributes(tokens, black_box, max_attrs)
    p_positive = float(black_box.predict_proba([text])[0, 1])
    return ExplainedText(text, tokens, attrs, p_positive)


# =========== PERTURBATIONS RECORDS ====================

def make_record(x, text, kept_attrs, strategy, distance, replacements=None):
    record = {"text": text, "strategy": strategy, "distance": float(distance)}

    for attr in x.attrs:
        record[f"t:{attr}"] = int(attr in kept_attrs)

    if replacements is not None:
        for attr in x.attrs:
            record[f"r:{attr}"] = replacements.get(attr)

    return record


def rebuild_text(tokens, replacements):
    result = []

    for token in tokens:
        if token not in replacements:
            result.append(token)
        elif replacements[token]:
            result.append(replacements[token])

    return " ".join(result)


def binary_distance(n_kept, n_total):
    if n_total == 0:
        return 0.0
    
    return 1.0 - np.sqrt(n_kept / n_total)


# =========== TOKEN SAMPLING ====================

def sample_uniform(rng, attrs):
    n_changed = int(rng.integers(1, len(attrs) + 1))
    changed = rng.choice(attrs, size=n_changed, replace=False)

    return set(map(str, changed))


def sample_bernoulli(rng, attrs, p):
    changed = {attr for attr in attrs if rng.random() < p}

    if not changed:
        changed = {
            attrs[
                int(rng.integers(len(attrs)))
                ]
        }

    return changed


def sample_changed(rng, attrs, mode, p):
    if mode == "uniform":
        return sample_uniform(rng, attrs)
    if mode == "bernoulli":
        return sample_bernoulli(rng, attrs, p)


# =========== DELETION PERTURBATION ====================

def perturb_deletion(x, n=N_SAMPLES, mode="uniform", p=BERNOULLI_P, mask_token=None, seed=SEED):
    rng = np.random.default_rng(seed)
    strategy = f"deletion_{mode}" + ("_mask" if mask_token else "")

    records = [make_record(x, x.text, set(x.attrs), strategy, distance=0.0)]
    if not x.attrs:
        return pd.DataFrame(records)

    for _ in range(n):
        changed = sample_changed(rng, x.attrs, mode, p)
        kept = set(x.attrs) - changed

        text = rebuild_text(x.tokens, {attr: (mask_token or "") for attr in changed})
        distance = binary_distance(len(kept), len(x.attrs))
        records.append(make_record(x, text, kept, strategy, distance))

    return pd.DataFrame(records)


# =========== MLM SUBSTITUTION ====================

def mask_first_occurrence(tokens, attr, mask_token):
    position = tokens.index(attr)
    masked = [mask_token if i == position else token for i, token in enumerate(tokens)]
    return " ".join(masked)


def mlm_candidates(fill_mask, tokens, attr, top_k=MLM_TOP_K):
    masked_text = mask_first_occurrence(tokens, attr, fill_mask.tokenizer.mask_token)

    candidates = []
    for prediction in fill_mask(masked_text):
        word = prediction["token_str"].strip().lower()
        if word.isalpha() and word != attr and word not in candidates:
            candidates.append(word)

    return candidates[:top_k]


def mlm_candidates_for(x, fill_mask, top_k=MLM_TOP_K):
    return {attr: mlm_candidates(fill_mask, x.tokens, attr, top_k) for attr in x.attrs}


def perturb_mlm(x, candidates, n=N_SAMPLES, mode="uniform", p=BERNOULLI_P, seed=SEED):
    rng = np.random.default_rng(seed)
    strategy = f"mlm_{mode}"
    attrs = [attr for attr in x.attrs if candidates[attr]]

    records = [make_record(x, x.text, set(x.attrs), strategy, distance=0.0)]
    if not attrs:
        return pd.DataFrame(records)

    for _ in range(n):
        changed = sample_changed(rng, attrs, mode, p)
        kept = set(x.attrs) - changed

        replacements = {}
        for attr in [attr for attr in attrs if attr in changed]:
            options = candidates[attr]
            replacements[attr] = options[int(rng.integers(len(options)))]

        text = rebuild_text(x.tokens, replacements)
        distance = binary_distance(len(kept), len(x.attrs))
        records.append(make_record(x, text, kept, strategy, distance, replacements))

    return pd.DataFrame(records)


# =========== NEIGHBOURHOOD STRATEGIES ====================

STRATEGIES = ["uniform deletion", "bernoulli deletion", "uniform mlm", "bernoulli mlm"]


def make_neighbourhood(x, strategy, candidates=None, seed=SEED):
    if strategy == "uniform deletion":
        return perturb_deletion(x, mode="uniform", seed=seed)
    if strategy == "bernoulli deletion":
        return perturb_deletion(x, mode="bernoulli", seed=seed)
    if strategy == "uniform mlm":
        return perturb_mlm(x, candidates, mode="uniform", seed=seed)
    if strategy == "bernoulli mlm":
        return perturb_mlm(x, candidates, mode="bernoulli", seed=seed)

    raise ValueError(f"unknown strategy: {strategy}")
