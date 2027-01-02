"""Phase 2: compare the Phase 1 ranking with the learned ranking on the 20 queries."""
import math

import pandas as pd
from scipy.stats import wilcoxon

from learned_ranker import make_training_table, process_query, rerank, run_phase1, train_without

MEASURES = ["P@10", "Recall@20", "MAP", "nDCG@10"]


def dcg(hits):
    """The formula of the course: the first hit counts fully, then hit / log2(place)."""
    total = hits[0]
    for place in range(2, len(hits) + 1):
        total += hits[place - 1] / math.log2(place)
    return total


def measure(ranking, relevant):
    """Calculate the 4 measures for one ranking."""
    hits = [1 if row in relevant else 0 for row in ranking]
    found, total = 0, 0
    for place, hit in enumerate(hits, start=1):
        if hit == 1:
            found += 1
            total += found / place
    return [sum(hits[:10]) / 10,                # P@10
            sum(hits[:20]) / len(relevant),     # Recall@20
            total / len(relevant),              # average precision (the mean of it is MAP)
            dcg(hits[:10]) / dcg([1] * 10)]     # nDCG@10, the best order is 10 relevant papers


# Test each query with a model that was trained on the other 19
queries = pd.read_csv("queries.csv")
table = make_training_table()
lines = []
for query in queries["query"]:
    marks = table[table["query"] == query]
    relevant = set(marks[marks["relevant"] == 1]["row"])
    processed, _ = process_query(query)
    phase1 = run_phase1(processed)
    old_ranking = phase1["ranking"]
    new_first = [row for row, score in rerank(train_without(query, table), processed, phase1, old_ranking)]
    new_ranking = new_first + old_ranking[50:]
    lines.append(measure(old_ranking, relevant) + measure(new_ranking, relevant))

columns = ["Phase 1 " + m for m in MEASURES] + ["Learned " + m for m in MEASURES]
results = queries[["query_id", "type", "topic", "query"]].join(pd.DataFrame(lines, columns=columns))
results.round(4).to_csv("results.csv", index=False)
topics = results.groupby("topic")[columns].mean().round(4)
topics.to_csv("results_by_topic.csv")
print(topics.T.to_string(), "\n")

# Is the difference real? The paired Wilcoxon test on the 20 queries
for m in MEASURES:
    old, new = results["Phase 1 " + m], results["Learned " + m]
    change = (new - old).round(8)  # equal changes must stay equal
    print(f"{m:10} Phase 1 {old.mean():.3f} | Learned {new.mean():.3f} | p = {wilcoxon(change).pvalue:.3f}")
