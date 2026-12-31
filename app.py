"""The search page (GUI). Run it with:  streamlit run app.py"""
import re
from html import escape

import streamlit as st

st.set_page_config(page_title="arXiv Paper Search")
st.title("arXiv Paper Search")

# The first start loads the papers and MiniLM. After that it stays in memory.
with st.spinner("Loading the papers and the model. This can take a minute..."):
    from learned_ranker import build_tables, learned_search, load_judgments
    from search_engine import df, search


@st.cache_resource(show_spinner="Preparing the learned ranking...")
def load_training_data():
    """Make the features of the 20 marked queries once."""
    queries, judgments = load_judgments()
    return queries, build_tables(queries, judgments)


RANKINGS = {"Phase 1 fusion ranking": "Hybrid (RRF)", "Learned ranking": "Learned", "BM25": "BM25", "Dense": "Dense"}

SNIPPET_LENGTH = 200
# Very common words that are not useful to highlight
COMMON_WORDS = ["a", "an", "and", "are", "as", "at", "by", "for", "from", "how", "in", "is", "it",
                "of", "on", "or", "that", "the", "this", "to", "we", "what", "when", "which", "with"]


def make_pattern(processed, phrases):
    """Build a pattern that finds the query words and phrases in a text."""
    parts = []
    for phrase in phrases:
        parts.append(r"\W+".join(phrase.split()))  # also matches "machine-translation"
    phrase_words = " ".join(phrases).split()
    for word in processed.split():
        if word not in COMMON_WORDS and word not in phrase_words:
            parts.append(re.escape(word))
    if not parts:
        return None
    return re.compile(r"\b(" + "|".join(parts) + r")\b", re.IGNORECASE)


def make_snippet(abstract, pattern):
    """Take about 200 characters, near the first query word if there is one."""
    start = 0
    match = pattern.search(abstract) if pattern else None
    if match and match.start() > 60:
        start = abstract.find(" ", match.start() - 60) + 1
    start = max(0, min(start, len(abstract) - SNIPPET_LENGTH))
    snippet = abstract[start:start + SNIPPET_LENGTH]
    before = "..." if start > 0 else ""
    after = "..." if start + SNIPPET_LENGTH < len(abstract) else ""
    return before + snippet + after


def highlight(text, pattern):
    """Put a yellow mark on every query word."""
    if pattern is None:
        return escape(text)
    html = ""
    end = 0
    for match in pattern.finditer(text):
        html += escape(text[end:match.start()])
        html += '<mark style="background-color:#ffe066;color:black">' + escape(match.group()) + "</mark>"
        end = match.end()
    return html + escape(text[end:])


query = st.text_input("Search", placeholder='Example: NLP, machin tranlation, "dialogue state tracking"')
model = RANKINGS[st.radio("Ranking", list(RANKINGS), horizontal=True)]
clicked = st.button("Search")

if clicked or query:  # changing the ranking also updates the results
    if model == "Learned":
        processed, phrases, results = learned_search(query, *load_training_data())
    else:
        processed, phrases, results = search(query, model)
    if processed == "":
        st.warning("Please write a query.")
    else:
        st.write("Searched for:")
        st.code(processed, language=None)
        if phrases:
            st.write("Only papers with this exact text:", ", ".join(phrases))
        if len(results) == 0:
            st.info("No papers found.")

        pattern = make_pattern(processed, phrases)
        for position in range(len(results)):
            row, score = results[position][:2]
            title = df.loc[row, "title"]
            link = df.loc[row, "arxiv_link"].replace("http://", "https://")
            snippet = make_snippet(df.loc[row, "abstract"], pattern)
            st.html(
                f"<h4>{position + 1}. {highlight(title, pattern)}</h4>"
                f'<a href="{escape(link)}" target="_blank">{escape(link)}</a>'
                f"<p>{highlight(snippet, pattern)}</p>"
                f"<b>Score: {score:.4f}</b>"
            )
            if model == "Learned":
                old_place, reasons = results[position][2:]
                with st.expander(f"Why is it here? Phase 1 place: {old_place}, learned place: {position + 1}"):
                    st.dataframe(reasons, hide_index=True)
            st.divider()
