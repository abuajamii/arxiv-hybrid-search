"""Phase 2: compare Phase 1 (RRF) with the learned ranker on the 20 queries."""
import math

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from learned_ranker import FEATURES, build_tables, get_signals, load_judgments, process_query, rerank, train

METRICS = ["P@10", "Recall@20", "MAP", "nDCG@10"]


def dcg(gains):
    """The formula of the course: the first gain, then gain / log2(position)."""
    return sum(gain if place == 1 else gain / math.log2(place) for place, gain in enumerate(gains, start=1))


def measure(ranking, relevant):
    gains = [1 if row in relevant else 0 for row in ranking]
    precisions = [sum(gains[:i + 1]) / (i + 1) for i in range(len(gains)) if gains[i] == 1]
    ideal = [1] * min(10, len(relevant))
    return [sum(gains[:10]) / 10, sum(gains[:20]) / len(relevant),
            sum(precisions) / len(relevant), dcg(gains[:10]) / dcg(ideal)]


queries, judgments = load_judgments()
tables = build_tables(queries, judgments)
processed = [process_query(query)[0] for query in queries["query"]]
signals = [get_signals(text) for text in processed]
relevant = [set(judgments[(judgments["query_id"] == i) & (judgments["relevant"] == 1)]["row"]) for i in queries["query_id"]]

# Test every query with a model that never saw it: train on 19, test on 1, repeat 20 times
results = []
for i in range(len(queries)):
    model = train(tables[:i] + tables[i + 1:])
    learned, scores = rerank(model, processed[i], signals[i])
    results.append(measure(signals[i][-1], relevant[i]) + measure(learned, relevant[i]))

columns = ["Phase 1 " + m for m in METRICS] + ["Learned " + m for m in METRICS]
table = pd.concat([queries[["query_id", "type", "topic", "query"]], pd.DataFrame(results, columns=columns)], axis=1)

if __name__ == "__main__":
    table.round(4).to_csv("results.csv", index=False)
    topics = table.groupby("topic")[columns].mean().round(4)
    topics.to_csv("results_by_topic.csv")
    print(topics.T.to_string(), "\n")
    for m in METRICS:
        before, after = table["Phase 1 " + m], table["Learned " + m]
        change = (after - before).round(8)  # equal changes must stay equal in the test
        print(f"{m:10} Phase 1 {before.mean():.3f} | Learned {after.mean():.3f} | p = {wilcoxon(change).pvalue:.3f}")
    final = train(tables)
    print("\nWeights:")
    for name, weight in zip(FEATURES, final[-1].coef_[0]):
        print(f"  {name:20} {weight:+.2f}")
