# arXiv Paper Search - Phase 1

A small search engine for 400 arXiv papers in **cs.CL** (Computation and Language).
It searches by the same words (BM25) and by the same meaning (Dense), then joins the two rankings with Reciprocal Rank Fusion (RRF).

**Team:** Yousof Abu Ajami, Muhammad Farhati
**Course:** Information Retrieval, Princess Sumaya University for Technology

## Run the search page

You need Python 3.12.

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

The page opens at http://localhost:8501. The first start downloads the MiniLM model, so it needs internet and can take a few minutes.

## Files

| File | What it does |
|---|---|
| `phase1_demo.ipynb` | **Start here.** Every step with its code and result (Google Colab) |
| `app.py` | The search page (Streamlit) |
| `search_engine.py` | The search code that the page uses: BM25, Dense, RRF and query handling |
| `corpus.csv` | The 400 papers: ID, title, abstract, full text, link, topic, pages, length, date |
| `collection_info.json` | The exact arXiv queries, dates and rules |
| `step1_collect_corpus.ipynb` | Collects the corpus from arXiv |
| `report/phase1_report.pdf` | Corpus statistics |
| `ai-logs/phase1/` | AI usage disclosure |

To use the Colab notebook, upload `corpus.csv` and run the cells from top to bottom.

## How it works

1. **Clean the query:** find quoted phrases, make the text lowercase, expand abbreviations, correct the spelling.
2. **BM25** ranks the papers by matching words in the title and abstract (k1 = 1.5, b = 0.75).
3. **Dense** ranks the papers by the meaning of the title and abstract.
4. **RRF** joins the two rankings: `score = 1 / (60 + BM25 rank) + 1 / (60 + Dense rank)`.
5. The page shows the **top 10** with the title, link, snippet, highlighted words and score.

## Example queries

| Query | What it shows |
|---|---|
| `machin tranlation` | Spelling correction |
| `NLP` | Abbreviation expansion |
| `MACHINE Translation` | Capital letters do not matter |
| `"dialogue state tracking"` | Exact phrase: only 2 papers |

## The corpus

100 papers for each topic: Machine Translation, Question Answering, Summarization and Dialogue Systems.
There are 325 long, 60 medium and 15 short papers, submitted from 18 May to 31 December 2025.

To collect it again, run `step1_collect_corpus.ipynb` in Google Colab. The project file gives no length group for a paper with exactly 6 pages, so we skipped these papers.
