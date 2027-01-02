"""Phase 2: the learned ranking. Logistic regression learns how important each feature is."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from search_engine import (bm25_search, dense_search, df, has_phrases, process_query, rrf,
                           split_words, tokenized_documents)

FEATURES = ["bm25_score", "dense_score", "bm25_rank", "dense_rank",
            "title_overlap", "abstract_overlap", "all_words_in_title", "length_ratio"]
COMMON_WORDS = {"a", "an", "and", "are", "can", "for", "from", "how", "if", "in", "is", "of", "on", "or", "the", "to", "what", "with"}


# Step 1: get the Phase 1 signals
def run_phase1(processed):
    """Run BM25, Dense and RRF, and keep their scores and rankings."""
    bm25_ranking, bm25_scores = bm25_search(processed)
    dense_ranking, dense_scores = dense_search(processed)
    rrf_scores = rrf([bm25_ranking, dense_ranking])
    ranking = [int(row) for row in (-rrf_scores).argsort(kind="stable") if rrf_scores[row] > 0]
    return {"ranking": ranking, "bm25_scores": bm25_scores, "dense_scores": dense_scores,
            "bm25_ranking": list(bm25_ranking), "dense_ranking": list(dense_ranking)}


# Step 2: make the 8 features
def rank_value(row, ranking):
    """The RRF value of a paper: 1 / (60 + place), or 0 if the paper was not found."""
    if row not in ranking:
        return 0
    return 1 / (60 + ranking.index(row) + 1)


def make_features(processed, phase1, row):
    """Describe one query and one paper with 8 numbers."""
    query = split_words(processed)
    words = set(query) - COMMON_WORDS
    title = set(split_words(df.loc[row, "title"]))
    abstract = set(split_words(df.loc[row, "abstract"]))
    word_count = max(len(words), 1)
    title_overlap = len(words & title) / word_count
    return {
        "bm25_score": phase1["bm25_scores"][row] / max(phase1["bm25_scores"].max(), 1e-9),
        "dense_score": phase1["dense_scores"][row],
        "bm25_rank": rank_value(row, phase1["bm25_ranking"]),
        "dense_rank": rank_value(row, phase1["dense_ranking"]),
        "title_overlap": title_overlap,
        "abstract_overlap": len(words & abstract) / word_count,
        "all_words_in_title": 1 if title_overlap == 1 else 0,
        "length_ratio": len(query) / len(tokenized_documents[row]),
    }


# Step 3: make the training table and train the model
def make_training_table():
    """One line for each mark: the query, the paper, the 8 features, and relevant (1 or 0)."""
    queries = pd.read_csv("queries.csv")
    marks = pd.read_csv("judgments.csv", dtype={"arxiv_id": str})
    row_of = {arxiv_id: row for row, arxiv_id in enumerate(df["arxiv_id"])}
    lines = []
    for query_id, query in zip(queries["query_id"], queries["query"]):
        processed, _ = process_query(query)
        phase1 = run_phase1(processed)
        query_marks = marks[marks["query_id"] == query_id]
        for arxiv_id, relevant in zip(query_marks["arxiv_id"], query_marks["relevant"]):
            row = row_of[arxiv_id]
            lines.append({"query": query, "row": row, "relevant": relevant, **make_features(processed, phase1, row)})
    return pd.DataFrame(lines)


def train_without(query, table):
    """Train the model on all the marked queries except this one, so there is no leakage."""
    others = table[table["query"].str.lower() != query.strip().lower()]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(others[FEATURES], others["relevant"])


# Step 4: give the first 50 papers a new order
def rerank(model, processed, phase1, ranking):
    """Score the first 50 papers with the model and sort them."""
    first = ranking[:50]
    features = pd.DataFrame([make_features(processed, phase1, row) for row in first], columns=FEATURES)
    scores = model.predict_proba(features)[:, 1]
    return sorted(zip(first, scores), key=lambda pair: -pair[1])


def explain(model, processed, phase1, row):
    """Effect = weight x value. Plus moves the paper up, minus moves it down."""
    values = pd.DataFrame([make_features(processed, phase1, row)])
    effects = model[0].transform(values)[0] * model[1].coef_[0]
    reasons = pd.DataFrame({"Feature": FEATURES, "Value": values.iloc[0].round(3).tolist(), "Effect": effects.round(2)})
    return reasons.sort_values("Effect", ascending=False)


# The search that the GUI uses
def learned_search(query, table, top=10):
    processed, phrases = process_query(query)
    if processed == "":
        return processed, phrases, []
    phase1 = run_phase1(processed)
    ranking = [row for row in phase1["ranking"] if has_phrases(row, phrases)]
    model = train_without(query, table)
    results = []
    for row, score in rerank(model, processed, phase1, ranking)[:top]:
        old_place = ranking.index(row) + 1
        results.append((row, score, old_place, explain(model, processed, phase1, row)))
    return processed, phrases, results
