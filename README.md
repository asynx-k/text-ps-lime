# PS-LIME for Text

Local explanations of a black-box text classifier with **Formal Concept Analysis (FCA)**, compared against **LIME**.

Like LIME, we perturb the text we want to explain and ask the black box to label every perturbed copy. Instead of fitting a linear model to those labels, we build a formal context (copies × words kept) and read the explanation off its concept lattice:

- a **hypothesis** is a set of words whose copies all get the same class (or ≥ a of them, for *a-weak* hypotheses);
- a **counterfactual** is a smallest set of words whose deletion breaks every hypothesis, so the class should flip;
- an **alterfactual** is a set of words that can be deleted without changing the class.

Every counterfactual is checked against the black box.

## Pipeline

1. **Data**: binary classification. [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) tweets (positive vs negative emotions, *surprise* dropped) and the [News Headlines Dataset for Sarcasm Detection](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection).
2. **Preprocessing**: lowercase, punctuation filtering, contraction expansion, duplicate removal, stop words.
3. **Black box**: stop-word filter → TF-IDF (1–2-grams) → XGBoost. Test accuracy is 97.6% on emotion and 77.2% on sarcasm.
4. **Neighbourhood**: 500 copies of the explained text, made by uniform or Bernoulli **word deletion**, or by **masked-LM substitution** (`distilroberta-base` proposes replacement words).
5. **FCA**: concepts with Close by One, then minimal pure and a-weak hypotheses, coverage and fidelity on a held-out neighbourhood.
6. **Comparison**: LIME on the same neighbourhood, counterfactuals and alterfactuals, and stability across random seeds.

## Notebooks

| Notebook | Content |
|---|---|
| `[90] BASELINE_full_pipeline` | End-to-end pipeline with uniform deletion |
| `[91] GOOD_full_pipeline` | Proximity weights, a-weak hypotheses, LIME, all neighbourhood strategies |
| `[92] EXCELLENT_full_pipeline` | Counterfactuals, alterfactuals and seed stability |
| `[93] SARCASM_full_pipeline` | The full pipeline on the sarcasm dataset, and MLM substitution vs deletion |

## Examples

How to read the lattices: each box is a concept, labelled with the words its copies all kept and the black-box labels of those copies (`neg` / `pos`). Green and red boxes are pure, grey ones are mixed. **Black frames** are minimal hypotheses, and **blue frames** are what is left after a counterfactual deletion.

**One decisive word.** In *"i just cannot feel accepted"*, every copy that keeps *accepted* is positive. The black box ignores the negation *cannot*.

![Lattice for "i just cannot feel accepted"](images/accepted.png)

**Two alternative words.** Either *supportive* or *well* keeps the tweet positive, so the counterfactual has to delete both.

![Lattice for "i feel i am being nutritionally supportive of it as well"](images/supportive.png)

**A negative tweet that flips.** *disgusted* is the only negative hypothesis. Deleting it leaves *well*, which the black box reads as positive.

![Lattice for "i feel slightly disgusted as well"](images/negative.png)

**a-weak hypotheses.** With a = 0.8, {feel, little, today} becomes a negative hypothesis (28 negative copies, 1 positive) next to the pure positive {mellow}.

![Alpha-weak lattice for "i feel a little mellow today"](images/alphaweak.png)

**Large lattices.** A tweet with 12 attributes (non-stop words) has 4096 concepts. Reduced to the hypotheses and what the counterfactual leaves, it shows a single decisive word, *eager*.

![Reduced lattice for a long tweet](images/counterfactualsmall.png)

### Sarcasm headlines

On the second dataset the black box relies on *The Onion*'s stock words:

- *area* alone makes *"area facebook user incredibly stupid"* sarcastic.
- *man* turns the *HuffPost* headline *"man records every detail of his life for 5 years"* into a false positive.
- {grandma, still} is a conjunction: neither word works alone. LIME can only split such a pair into two additive weights.

Deletion pushes this black box towards *not sarcastic*, so most non-sarcastic headlines have no deletion counterfactual. MLM substitution finds one: *"teenage gunfight with isis"* becomes sarcastic as *"teenage gunfight with **man**"*. Over 50 test headlines:

| | deletion | MLM substitution |
|---|---|---|
| counterfactual found for a *not sarcastic* prediction | 32% | 92–96% |
| counterfactual size | 1.75–1.85 words | 1.2–1.5 words |
| counterfactual flips the black box | always | 44–76% of its copies |
| LIME fidelity on a held-out neighbourhood | 0.93–0.96 | 0.81–0.88 |
| pure hypotheses stable across seeds (Jaccard) | 1.00 | 0.41–0.45 |

Deletion gives exact, stable explanations, but only in the direction the black box drifts. MLM explains the other direction, at the cost of noisier hypotheses.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies. 
Although, all dependencies can also be installed via a requirements.txt file.

### 1. Clone the repository

```sh
git clone https://github.com/asynx-k/text-ps-lime.git
cd text-ps-lime
```

### 2. Install dependencies

```sh
uv sync
```

### No virtual environment route
Alternatively, you can simply install all necessary dependencies without creating a virtual environment (requires Python 3.14+). This also installs the project package itself, so the notebooks can import `text_ps_lime`.

```sh
pip install -r requirements.txt
```