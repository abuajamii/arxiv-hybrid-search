# arXiv Paper Search

A search engine for 400 arXiv papers about language (cs.CL).

- **Phase 1:** searches by the same words (BM25) and the same meaning (Dense), then joins the two rankings with RRF.
- **Phase 2:** a learned ranking (logistic regression) reorders the first 50 papers, and the page shows why each paper got its place.

**Team:** Yousof Abu Ajami, Muhammad Farahteh

**Demo video:** the link will be added here

## Run it with one command

You need [Docker](https://www.docker.com/products/docker-desktop/) and Git. Docker must be running.

```bash
git clone https://github.com/abuajamii/arxiv-hybrid-search.git
cd arxiv-hybrid-search
docker compose up --build
```

Then open **http://localhost:8501**. The first build took about 5 minutes on our computer. To stop, press `Ctrl + C`.

## Try it

1. Search `how to translate rare languages?` with **Phase 1 fusion ranking**.
2. Search it again with **Learned ranking**.
3. Open **Why is it here?** under a paper. It shows the Phase 1 place, the new place, and the effect of each feature.

If the query is one of our 20 test queries, the page trains the model on the other 19, so the results are the same as in our report.

## Results

Average of 20 queries. Each query is tested with a model that never saw it.

| Measure | Phase 1 | Learned | p-value |
|---|---|---|---|
| P@10 | 0.700 | 0.695 | 1.000 |
| Recall@20 | 0.478 | 0.526 | 0.040 |
| MAP | 0.627 | 0.664 | 0.090 |
| nDCG@10 | 0.715 | 0.746 | 0.472 |

The learned ranking is a little better on three measures and about the same on P@10. We cannot prove that it is better: we ran 4 tests, so p should be below 0.0125 (Wilcoxon signed-rank test). The results for each topic are in the [evaluation report](report/evaluation_report.pdf).

To run the evaluation again:

```bash
docker compose run --rm app python evaluate.py
```

## Files

| File | What it is |
|---|---|
| `app.py` | The search page (GUI) |
| `search_engine.py` | Phase 1: BM25, Dense, RRF and query cleaning |
| `learned_ranker.py` | Phase 2: the 8 features, the model and the explanation |
| `evaluate.py` | Compares the two rankings and runs the test |
| `queries.csv` | The 20 queries, the rule for a relevant paper, and why each query is hard |
| `judgments.csv` | The marks: 1 = relevant, 0 = not relevant |
| `results.csv`, `results_by_topic.csv` | The result of each query and of each topic |
| `corpus.csv` | The 400 papers |
| `Dockerfile`, `docker-compose.yml`, `requirements.txt` | Docker setup |
| `step1_collect_corpus.ipynb`, `phase1_demo.ipynb` | Phase 1 notebooks |
| `report` | The reports (PDF) |
| `ai-logs` | AI usage for each phase |
