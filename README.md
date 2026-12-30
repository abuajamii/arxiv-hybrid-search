# arXiv Paper Search - Phase 1

A search engine for 400 arXiv papers about language (cs.CL). It searches by the same words (BM25) and by the same meaning (Dense), then joins the two rankings with RRF.

**Team:** Yousof Abu Ajami, Muhammad Farahteh

## Files

| File | What it is |
|---|---|
| `phase1_demo.ipynb` | **Start here.** The code and the result of every step |
| `app.py` | The search page (GUI) |
| `search_engine.py` | The search code that the page uses |
| `corpus.csv` | The 400 papers |
| `step1_collect_corpus.ipynb` | How we collected the papers |
| `report` | The corpus report (PDF) |
| `ai-logs` | AI usage |

## Run the search page

You need Python 3.12.

```bash
pip install pandas numpy rank_bm25 sentence-transformers rapidfuzz pyspellchecker streamlit
python -m streamlit run app.py
```

## Run the notebook

Open `phase1_demo.ipynb` in Google Colab and run the cells from top to bottom. The first cell gets the papers from this repo.
