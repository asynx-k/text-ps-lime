import re
from functools import cache

import spacy

# =========== LABELS BINARIZING ====================

CLASSES = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}

SURPRISE = 5

CLASS_BINARY = {
    0: 0,
    3: 0,
    4: 0,
    1: 1,
    2: 1,
}

BINARY_CLASSES = {0: "negative", 1: "positive"}


def binarize_labels(df):
    df = df[df.label != SURPRISE].copy()
    df["label"] = df.label.map(CLASS_BINARY)
    return df

# =========== PUNCTUATION ====================

PUNCT_PATTERN = re.compile(r"[^\w\s]|_")
SPACE_PATTERN = re.compile(r"\s+")


def filter_punctuation(text):
    removed = PUNCT_PATTERN.sub(" ", text)
    white_space_clean = SPACE_PATTERN.sub(" ", removed).strip()
    return white_space_clean


# =========== CONTRACTIONS ====================

CONTRACTIONS = {
    # not
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "hasn't": "has not", "haven't": "have not", "hadn't": "had not",
    "won't": "will not", "can't": "cannot", "couldn't": "could not",
    "wouldn't": "would not", "shouldn't": "should not", "mustn't": "must not",
    "mightn't": "might not", "needn't": "need not", "shan't": "shall not",
    "oughtn't": "ought not", "ain't": "am not",
    # am / are / is
    "i'm": "i am", "you're": "you are", "we're": "we are", "they're": "they are",
    "who're": "who are", "what're": "what are",
    "he's": "he is", "she's": "she is", "it's": "it is", "that's": "that is",
    "there's": "there is", "here's": "here is", "what's": "what is",
    "where's": "where is", "who's": "who is", "how's": "how is",
    "why's": "why is", "when's": "when is", "let's": "let us",
    # have
    "i've": "i have", "you've": "you have", "we've": "we have", "they've": "they have",
    "who've": "who have", "would've": "would have", "could've": "could have",
    "should've": "should have", "might've": "might have", "must've": "must have",
    "wouldn't've": "would not have", "couldn't've": "could not have",
    "shouldn't've": "should not have", "i'd've": "i would have",
    # will
    "i'll": "i will", "you'll": "you will", "he'll": "he will", "she'll": "she will",
    "we'll": "we will", "they'll": "they will", "it'll": "it will",
    "that'll": "that will", "this'll": "this will", "there'll": "there will",
    "who'll": "who will", "what'll": "what will",
    # would
    "i'd": "i would", "you'd": "you would", "he'd": "he would", "she'd": "she would",
    "we'd": "we would", "they'd": "they would", "it'd": "it would",
    "that'd": "that would", "who'd": "who would",
    # other
    "y'all": "you all",
}

REAL_WORDS = {"ill", "well", "were", "hell", "shell", "id", "wed", "shed", "its", "lets", "whore"}

NO_APOSTROPHE = {k.replace("'", ""): v for k, v in CONTRACTIONS.items()
                 if k.replace("'", "") not in REAL_WORDS}

SLANG = {
    "gonna": "going to", "wanna": "want to", "gotta": "got to", "dunno": "do not know",
    "kinda": "kind of", "sorta": "sort of", "outta": "out of", "lotta": "lot of",
    "lemme": "let me", "gimme": "give me", "imma": "i am going to", "ima": "i am going to",
    "cuz": "because", "coz": "because", "cos": "because",
    "u": "you", "ur": "your", "ya": "you", "idk": "i do not know", "tbh": "to be honest",
}

TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:(?:['’]|\s)(?:t|s|m|ve|ll|re|d)\b)*")

def expand_contractions(text):
    tokenized = TOKEN_PATTERN.findall(text)

    def replace(token):
        key = re.sub(r"['’\s]", "'", token)

        expanded = (
            CONTRACTIONS.get(key)
            or NO_APOSTROPHE.get(key.replace("'", ""))
            or SLANG.get(key)
        )

        if expanded is None:
            return token
        return expanded

    return " ".join(map(replace, tokenized))


def normalize_text(text):
    return expand_contractions(filter_punctuation(text.lower()))


# =========== STOPWORDS ====================

FUNCTION_WORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "with", "by", "from", "as",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "it", "its", "this", "that", "these", "those",
    "my", "me", "myself", "you", "your", "he", "him", "his", "she", "her",
    "we", "our", "they", "them", "their",
}
WEB = {"href", "http", "https", "www", "com", "img", "src", "amp"}
LETTERS = set("abcdefghijklmnopqrstuvwxyz")

STOPWORDS = FUNCTION_WORDS | WEB | LETTERS


def remove_stopwords(text):
    filtered_tokens = [token for token in text.split() if token not in STOPWORDS]
    return " ".join(filtered_tokens)


def remove_stopwords_all(texts):
    return [remove_stopwords(text) for text in texts]


# =========== LEMMATIZATION ====================

@cache
def load_spacy():
    return spacy.load("en_core_web_sm", disable=["parser", "ner"])


def lemmatize(text):
    doc = load_spacy()(text)
    return " ".join(token.lemma_.lower() for token in doc if not token.is_space)


# =========== FULL PREPROCESSING ====================

def preprocess_text(text, lemmatization=False, stopwords_removal=False):
    text = normalize_text(text)

    if lemmatization:
        text = lemmatize(text)

    if stopwords_removal:
        text = remove_stopwords(text)

    return text
