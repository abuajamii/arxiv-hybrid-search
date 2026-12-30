# AI usage - Phase 1

| Tool | Version | Transcript | What it covers |
|---|---|---|---|
| Claude (Anthropic) | Claude Opus 5.6 | https://claude.ai/share/1237ea59-4cb1-466a-8c84-62e2dadada3c | Project plan, collection notebook, all search code, the search page, tests, README, corpus report and a study guide |

Muhammad did not use any AI tool.

An earlier version of Phase 1 (November 2026) is in the Git history. It was also made with help from Claude (Opus 5.5). This version was built again from zero.

Claude wrote the code and the first version of the documents. We ran the collection, the notebook and the search page ourselves, and we reported the problems.

## Problems we found and how they were fixed

| Problem | How it was found | Fix |
|---|---|---|
| The collection stopped at 77 papers in a topic | We ran it and saw `NOT COMPLETE`. Claude first blamed its own limit of 60 long papers. A second topic then also stopped at exactly 77, so that explanation was not enough | The limit was removed, and the search now goes one month at a time |
| The spelling code did not correct `machin`, and changed the correct word "abortion" to "ablation" | Testing | It now uses an English dictionary |
| The upload button in the notebook never became active | We ran it and it kept waiting | We upload the file with the arrow in Colab |

## How we checked the result

- The collection notebook has 9 checks, and all of them passed on our 400 papers.
- We ran every cell of the demo notebook in Google Colab.
- We tried 9 searches on the search page on our computer and compared the papers and scores with the expected results.

## Why cs.CL and these four topics

We chose language papers because we use translation, chatbots and summaries in our daily life. We already knew what these tools do, so it was easier for us to check if a search result was relevant.

## Decisions

**Made by the team**

- Build Phase 1 again from zero with a new corpus.
- Keep only the required features, with no extra models.

**Suggested by Claude and accepted by the team**

- RRF with k = 60, and MiniLM for the Dense search.
- Search only the title and abstract.
- A paper belongs to a topic only if the topic is in its title.
- Skip papers with exactly 6 pages.
