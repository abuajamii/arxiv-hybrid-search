"""The search code: BM25, Dense, RRF and query handling.

The Colab notebook phase1_demo.ipynb explains the same code step by step.
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from rapidfuzz.distance import DamerauLevenshtein
from sentence_transformers import SentenceTransformer
from spellchecker import SpellChecker


# ------------------------------------------------------------
# BM25: the same words
# ------------------------------------------------------------
def split_words(text):
    """Make the text lowercase and split it into words without punctuation."""
    return re.findall(r"\w+", text.lower())


# 1. Load the papers. We search in the title and the abstract.
df = pd.read_csv("corpus.csv", dtype={"arxiv_id": str}, keep_default_na=False)
documents = (df["title"] + " " + df["abstract"]).tolist()

# 2. Split every paper into words
tokenized_documents = []
for document in documents:
    tokenized_documents.append(split_words(document))

# 3. Build BM25 (k1 = how much repeated words help, b = how much length matters)
bm25 = BM25Okapi(tokenized_documents, k1=1.5, b=0.75)


def bm25_search(query):
    """Return the row numbers of matching papers (best first) and all scores."""
    scores = bm25.get_scores(split_words(query))
    ranking = []
    for row in np.argsort(-scores, kind="stable"):
        if scores[row] > 0:  # score 0 means no query word is in the paper
            ranking.append(int(row))
    return ranking, scores


# ------------------------------------------------------------
# Dense: the same meaning
# ------------------------------------------------------------
# 1. Load the model that turns text into 384 numbers
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Turn every paper into numbers.
#    normalize_embeddings=True gives every vector length 1,
#    so the dot product is the cosine similarity.
document_vectors = model.encode(documents, normalize_embeddings=True)


def dense_search(query):
    """Return the row numbers of all papers (best first) and all scores."""
    if not query.strip():
        return [], np.zeros(len(documents))
    query_vector = model.encode(query, normalize_embeddings=True)
    scores = document_vectors @ query_vector
    ranking = np.argsort(-scores, kind="stable").tolist()
    return ranking, scores


# ------------------------------------------------------------
# RRF: join the two rankings
# ------------------------------------------------------------
K = 60  # the standard RRF value


def rrf(rankings):
    """Reciprocal Rank Fusion: every ranking gives a paper 1 / (K + rank) points."""
    scores = np.zeros(len(df))
    for ranking in rankings:
        for position in range(len(ranking)):
            rank = position + 1  # the first paper has rank 1
            scores[ranking[position]] += 1 / (K + rank)
    return scores


def hybrid_search(query):
    """Return the row numbers of matching papers (best first) and all scores."""
    bm25_ranking, bm25_scores = bm25_search(query)
    dense_ranking, dense_scores = dense_search(query)
    scores = rrf([bm25_ranking, dense_ranking])

    ranking = []
    for row in np.argsort(-scores, kind="stable"):
        if scores[row] > 0:
            ranking.append(int(row))
    return ranking, scores


# ------------------------------------------------------------
# Query handling: phrases, lowercase, abbreviations, spelling
# ------------------------------------------------------------
# Every abbreviation here is defined in our papers
ABBREVIATIONS = {
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "ml": "machine learning",
    "mt": "machine translation",
    "nmt": "neural machine translation",
    "qa": "question answering",
    "llm": "large language model",
    "llms": "large language models",
    "rag": "retrieval augmented generation",
    "ner": "named entity recognition",
    "asr": "automatic speech recognition",
    "cot": "chain of thought",
    "dst": "dialogue state tracking",
    "tod": "task oriented dialogue",
    "rl": "reinforcement learning",
    "kg": "knowledge graph",
}

# How many times each word is used in our titles and abstracts
word_counts = Counter()
for document in tokenized_documents:
    word_counts.update(document)

# Spelling dictionary: English words + the words of our titles + words our papers repeat
known_words = set(SpellChecker(language="en").word_frequency.words())
for title in df["title"]:
    known_words.update(split_words(title))
for word in word_counts:
    if word_counts[word] >= 2:
        known_words.add(word)

# Suggestions: we only correct to words that our papers use at least 3 times
suggestions = []
for word in word_counts:
    if word_counts[word] >= 3 and word.isalpha() and len(word) >= 4:
        suggestions.append(word)


def find_phrases(query):
    """Get the text between quotes. Example: "machine translation" quality"""
    query = query.replace("\u201c", '"').replace("\u201d", '"')  # curly quotes
    parts = query.split('"')
    phrases = []
    # with quotes, the parts at positions 1, 3, 5... are inside the quotes
    for i in range(1, len(parts) - 1, 2):
        words = split_words(parts[i])
        if words:
            phrases.append(" ".join(words))
            parts[i] = " "
    return phrases, " ".join(parts)


def correct_word(word):
    """Return the closest known word, or the same word if it is already fine."""
    if word in known_words or not word.isalpha() or len(word) < 4:
        return word
    max_distance = 1 if len(word) < 8 else 2  # longer words may have 2 mistakes
    best_word = word
    best_distance = max_distance + 1
    for suggestion in suggestions:
        distance = DamerauLevenshtein.distance(word, suggestion, score_cutoff=max_distance)
        if distance > max_distance:
            continue
        closer = distance < best_distance
        same_but_more_common = (distance == best_distance
                                and word_counts[suggestion] > word_counts[best_word])
        if closer or same_but_more_common:
            best_word = suggestion
            best_distance = distance
    return best_word


def process_query(query):
    """Return the cleaned query and the list of exact phrases."""
    phrases, rest = find_phrases(query)
    words = []
    for word in split_words(rest):  # split_words also makes it lowercase
        if word in ABBREVIATIONS:
            # keep the short form too, because many papers use only the short form
            words.append(word)
            words.extend(ABBREVIATIONS[word].split())
        else:
            words.append(correct_word(word))
    processed = " ".join(phrases + words)
    return processed, phrases


def has_phrases(row, phrases):
    """True if the title and abstract contain every phrase, word by word."""
    text = " " + " ".join(tokenized_documents[row]) + " "
    for phrase in phrases:
        if " " + phrase + " " not in text:
            return False
    return True


def search(query, model="Hybrid (RRF)", top=10):
    """Clean the query, search with the chosen model, and return the top results."""
    processed, phrases = process_query(query)
    if model == "BM25":
        ranking, scores = bm25_search(processed)
    elif model == "Dense":
        ranking, scores = dense_search(processed)
    else:
        ranking, scores = hybrid_search(processed)

    results = []
    for row in ranking:
        if len(results) == top:
            break
        if has_phrases(row, phrases):
            results.append((row, float(scores[row])))
    return processed, phrases, results


if __name__ == "__main__":
    query = "low-resource machine translation"
    for model_name in ["BM25", "Dense", "Hybrid (RRF)"]:
        processed, phrases, results = search(query, model_name)
        print("\n" + model_name)
        for row, score in results[:5]:
            print("  ", round(score, 4), df.loc[row, "title"])
