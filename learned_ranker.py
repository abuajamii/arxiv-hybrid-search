"""Phase 2: the learned ranker. Logistic regression learns how important each signal is."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from search_engine import (bm25_search, dense_search, df, has_phrases, process_query, rrf,
                           split_words, tokenized_documents)

CANDIDATES = 50  # the model reorders the first 50 papers of Phase 1
FEATURES = ["bm25_score", "dense_score", "bm25_rank", "dense_rank",
            "title_overlap", "abstract_overlap", "all_words_in_title", "length_ratio"]
COMMON_WORDS = {"a", "an", "and", "are", "can", "for", "from", "how", "if", "in", "is", "of", "on", "or", "the", "to", "what", "with"}


def get_signals(processed):
    """Run BM25 and Dense once, and join them with RRF like Phase 1."""
    bm25_ranking, bm25_scores = bm25_search(processed)
    dense_ranking, dense_scores = dense_search(processed)
    rrf_scores = rrf([bm25_ranking, dense_ranking])
    ranking = [int(row) for row in np.argsort(-rrf_scores, kind="stable") if rrf_scores[row] > 0]
    return bm25_ranking, bm25_scores, dense_ranking, dense_scores, ranking


def make_features(processed, signals, rows):
    """Turn every query-paper pair into 8 numbers."""
    bm25_ranking, bm25_scores, dense_ranking, dense_scores, ranking = signals
    query_length = len(split_words(processed))
    words = set(split_words(processed)) - COMMON_WORDS
    best_bm25 = max(bm25_scores.max(), 1e-9)
    bm25_place = {row: place for place, row in enumerate(bm25_ranking, start=1)}
    dense_place = {row: place for place, row in enumerate(dense_ranking, start=1)}
    features = []
    for row in rows:
        title = set(split_words(df.loc[row, "title"]))
        abstract = set(split_words(df.loc[row, "abstract"]))
        title_overlap = len(words & title) / max(len(words), 1)
        features.append([
            bm25_scores[row] / best_bm25,                                  # same words (0 to 1)
            dense_scores[row],                                             # same meaning
            1 / (60 + bm25_place[row]) if row in bm25_place else 0,        # place in BM25
            1 / (60 + dense_place[row]),                                   # place in Dense
            title_overlap,                                                 # query words in the title
            len(words & abstract) / max(len(words), 1),                    # query words in the abstract
            1 if title_overlap == 1 else 0,                                # all the words are in the title
            query_length / len(tokenized_documents[row]),                  # query length / paper length
        ])
    return np.array(features, dtype=float)


def load_judgments():
    """Read the queries and the papers that we marked."""
    queries = pd.read_csv("queries.csv")
    judgments = pd.read_csv("judgments.csv", dtype={"arxiv_id": str})
    row_of = {df.loc[row, "arxiv_id"]: row for row in range(len(df))}
    judgments["row"] = judgments["arxiv_id"].map(row_of)
    return queries, judgments


def build_tables(queries, judgments):
    """Make one (features, labels) table for each marked query."""
    tables = []
    for query_id, query in zip(queries["query_id"], queries["query"]):
        marked = judgments[judgments["query_id"] == query_id]
        processed, _ = process_query(query)
        tables.append((make_features(processed, get_signals(processed), marked["row"]), marked["relevant"].to_numpy()))
    return tables


def train(tables):
    """Train on a list of (features, labels), one table for each query."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(np.vstack([table[0] for table in tables]), np.concatenate([table[1] for table in tables]))
    return model


def rerank(model, processed, signals, phrases=()):
    """Reorder the first 50 papers with the model. The rest stay in the Phase 1 order."""
    ranking = [row for row in signals[-1] if has_phrases(row, phrases)]
    first = ranking[:CANDIDATES]
    scores = model.predict_proba(make_features(processed, signals, first))[:, 1]
    order = np.argsort(-scores, kind="stable")
    return [first[i] for i in order] + ranking[CANDIDATES:], [float(scores[i]) for i in order]


def learned_search(query, queries, tables, top=10):
    """Search with the learned ranking. If the query is one of our 20, the model is trained on the other 19."""
    processed, phrases = process_query(query)
    if processed == "":
        return processed, phrases, []
    others = [table for table, known in zip(tables, queries["query"]) if known.lower() != query.strip().lower()]
    model = train(others)
    signals = get_signals(processed)
    ranking, scores = rerank(model, processed, signals, phrases)
    phase1_ranking = [row for row in signals[-1] if has_phrases(row, phrases)]
    results = []
    for row, score in list(zip(ranking, scores))[:top]:
        old_place = phase1_ranking.index(row) + 1
        results.append((row, score, old_place, explain(model, processed, signals, row)))
    return processed, phrases, results


def explain(model, processed, signals, row):
    """Effect of a feature = weight x value. Plus moves the paper up, minus moves it down."""
    values = make_features(processed, signals, [row])
    effects = model[0].transform(values)[0] * model[-1].coef_[0]
    table = pd.DataFrame({"Feature": FEATURES, "Value": values[0].round(3), "Effect": effects.round(2)})
    return table.sort_values("Effect", ascending=False)
