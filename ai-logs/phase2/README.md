# AI usage - Phase 2

| Tool | Version | Transcript | What it covers |
|---|---|---|---|
| Claude (Anthropic) | Claude Opus 5.6 | [Shared chat](https://claude.ai/share/1237ea59-4cb1-466a-8c84-62e2dadada3c) (the same chat as Phase 1, Phase 2 is the second part) | Query ideas, suggested relevance marks, features, model, evaluation code, GUI switch, Docker files, README, report and video script |

We also used an AI audit report of commit `ba87fe8` (31 December 2026) to find problems. The name of that tool will be added here.

Claude wrote the code and the first version of the documents. We ran the app and Docker on our computer.

## Relevance marks

- There are 987 marks. Claude suggested all of them first, mostly from the title and a part of the abstract.
- 966 were in an Excel sheet. Yousof checked some of the titles, not all of them. He changed 6 answers. After a second look at the abstracts, 3 of the 6 went back to relevant.
- The other 21 are papers that the learned ranking put in its first 20. Claude marked them, and the team did not check them one by one.
- After the audit, 9 papers that were wrongly marked not relevant were corrected.

## Problems we found and how they were fixed

| Problem | How it was found | Fix |
|---|---|---|
| 18 papers in the learned top 20 had no mark, so they counted as not relevant | Claude checked the first results | They were marked, and both rankings were scored again |
| Claude told us to say that nothing changed after we saw the results. That was not exact, because some marks changed | Yousof asked "Are you sure?" | The sentence was corrected here and in the report |
| Docker did not install on drive D, but Claude's install file still said "Finished" | Yousof ran it and sent a screenshot | The old Docker on drive C was removed first |
| 9 marks were wrong, for example "Dataset and Study on Physician Intent..." for the query `dialogue dataset` | The audit found 1. Claude then scanned all 20 queries and found 8 more | Corrected, and both rankings were scored again |
| The learned ranking could lose papers when the query has an exact phrase in quotes (8 results, but Phase 1 gave 10) | The audit | The phrase is now checked before the first 50 papers are taken |
| The length feature used only the paper length, but the project file asks for a length ratio | The audit | Changed to query length / paper length. We kept it although P@10 became lower |
| Equal changes were not always equal in the Wilcoxon test, because of very small rounding errors | A p-value in the audit was different from ours | The changes are now rounded before the test |
| Yousof asked for simpler code. In the first simpler version, 2 queries with capital letters ("AI" and "RAG") were also in their own training data (leakage) | Claude compared the old and the new code on 30 searches and the results were different | Fixed. The simple code now gives exactly the same results as before |
| `bm25_rank` got a negative weight, so papers with no query word can move up | The "Why is it here?" table | Not changed, because tuning after the results is not fair. It is a failure case in the report |

## How we checked the result

- The model is tested only on queries that it never saw (train on 19, test on 1).
- The page gives the same P@10 as `evaluate.py` for all 20 queries.
- Yousof built and started the app with Docker, searched `personalized chatbot`, and got the expected first paper. This was before the fixes from the audit.

## Decisions

**Made by the team**

- We chose the queries from a longer list of ideas. Some were later replaced because they had fewer than 20 relevant papers.
- Yousof wrote the explanations of the 2 helped and 2 hurt cases from the "Why is it here?" tables. Claude asked guiding questions, added facts such as the places, and fixed the English. In the VietMix case, Claude also corrected one point: the plus from `bm25_rank` comes from a low BM25 place, not from a good match.
- Check the project with a second audit, and fix the problems that were real.

**Suggested by Claude and accepted by the team**

- Logistic regression, the 8 features, and reordering the first 50 papers.
- Train on 19 queries and test on 1, and the Wilcoxon test.
