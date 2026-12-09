from hashlib import sha256
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from theory import render_theory
from ai_context import publish_sentiment
from results_view import result_card, empty_result, labeled_bars
from sklearn.feature_extraction.text import CountVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from data import clean_labels, load_table, numeric_values


SAMPLE_COMMENTS = pd.DataFrame({
    "Comment": [
        "The support team was excellent and solved my problem quickly!",
        "My internet keeps dropping and the service is terrible.",
        "The price is okay. Nothing special about the service.",
        "I love the reliable connection and friendly customer support.",
        "I am frustrated with the billing errors and long wait times.",
        "My new contract started this month.",
        "Great, another outage. Just what I needed.",
        "The technician was helpful, but the monthly charges are too high.",
    ],
    "Rating": [5, 1, 3, 5, 1, 3, 1, 2],
})


def analyze_text(table: pd.DataFrame, text_column: str, rating_column: str | None) -> dict:
    text = clean_labels(table[text_column]).dropna()
    if text.empty:
        raise ValueError("The selected text column has no nonblank comments.")
    analyzer = SentimentIntensityAnalyzer()
    documents = pd.DataFrame({
        "Text": text,
        "Characters": text.str.len(),
        "Words": text.str.findall(r"\b\w+\b").str.len(),
        "Compound sentiment": [analyzer.polarity_scores(value)["compound"] for value in text],
    })
    documents["Sentiment"] = np.select(
        [documents["Compound sentiment"] >= 0.05, documents["Compound sentiment"] <= -0.05],
        ["Positive", "Negative"], default="Neutral",
    )
    if rating_column is not None:
        documents["Rating"] = numeric_values(table[rating_column]).reindex(text.index)
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2000)
    try:
        matrix = vectorizer.fit_transform(text)
        names = vectorizer.get_feature_names_out()
        counts = np.asarray(matrix.sum(axis=0)).ravel()
        frequency = pd.DataFrame({"Term": names, "Count": counts}).sort_values(
            ["Count", "Term"], ascending=[False, True]
        )
        preview_names = frequency["Term"].head(25).tolist()
        positions = [vectorizer.vocabulary_[name] for name in preview_names]
        preview = pd.DataFrame(matrix[:20, positions].toarray(), columns=preview_names)
        preview.index = documents.index[:20] + 1
        preview.index.name = "Source row"
    except ValueError:
        frequency = pd.DataFrame(columns=["Term", "Count"])
        preview = pd.DataFrame()
    return {"documents": documents, "frequencies": frequency, "matrix": preview,
            "excluded": len(table) - len(documents)}


def render_text_analysis(result_panel=None):
    if result_panel is None:
        st.subheader("Text & Sentiment")
    render_theory("text")
    upload = st.file_uploader("Upload comments or reviews", type=["csv", "xlsx"], key="text_upload")
    if upload is None:
        st.caption("Synthetic sample comments are shown below. They are separate from the Telco customer data.")
        table = SAMPLE_COMMENTS
        source = "synthetic"
    else:
        contents = upload.getvalue()
        source = sha256(contents).hexdigest()
        try:
            table = load_table(upload.name, contents)
        except (ValueError, OSError, KeyError, BadZipFile, ParseError):
            st.error("The comments file could not be read. Use a valid CSV or Excel workbook.")
            return
    with st.expander("Preview comments"):
        st.dataframe(table.head(8), hide_index=True, width="stretch")
    text_columns = [column for column in table if numeric_values(table[column]) is None]
    if not text_columns:
        st.info("Include a text column containing comments or reviews.")
        return
    text_column = st.selectbox("Text column", text_columns)
    ratings = [column for column in table if numeric_values(table[column]) is not None]
    options = ["None", *ratings]
    default_rating = next((column for column in ratings if str(column).lower() == "rating"), "None")
    rating = st.selectbox("Optional numeric rating", options, index=options.index(default_rating))
    settings = (source, text_column, rating)
    if st.button("Analyze text"):
        st.session_state.pop("text_result", None)
        try:
            result = analyze_text(table, text_column, None if rating == "None" else rating)
        except ValueError as error:
            st.error(str(error))
            return
        st.session_state.text_result = (settings, result)
    saved = st.session_state.get("text_result")
    if saved and saved[0] == settings:
        result = saved[1]
        publish_sentiment(settings, result)
        documents = result["documents"]
        counts = documents.Sentiment.value_counts()
        leaders = counts[counts.eq(counts.max())]
        headline = f"{leaders.index[0]} is the most common sentiment ({leaders.iloc[0] / len(documents):.1%})" if len(leaders) == 1 else "No single sentiment category dominates"
        result_card(result_panel, "sentiment", headline,
                    f"{counts.get('Positive', 0):,} positive, {counts.get('Negative', 0):,} negative, and {counts.get('Neutral', 0):,} neutral comments were found among {len(documents):,} usable comments.",
                    scope="Synthetic sample comments · separate from customer data" if source == "synthetic" else "Separate comments upload · not linked to the shared customer dataset",
                    caution="These are local VADER labels, not a customer satisfaction score. Sarcasm, context, and language can change their meaning.")
        with result_panel if result_panel is not None else st.container():
            count, length = st.columns(2)
            count.metric("Comments analyzed", f"{len(documents):,}")
            length.metric("Mean review length (words)", f"{documents.Words.mean():.1f}")
        st.caption(f"Blank comments excluded {result['excluded']:,}")
        distribution = documents.Sentiment.value_counts().rename_axis("Sentiment").reset_index(name="Count")
        with result_panel if result_panel is not None else st.container():
            st.altair_chart(labeled_bars(distribution, "Sentiment", "Count", title="Comments"), width="stretch")
        frequency = result["frequencies"]
        left, right = st.columns(2)
        left.markdown("**Word frequencies**")
        left.dataframe(frequency[~frequency.Term.str.contains(" ")].head(15), hide_index=True, width="stretch")
        right.markdown("**Phrase frequencies**")
        right.dataframe(frequency[frequency.Term.str.contains(" ")].head(15), hide_index=True, width="stretch")
        with st.expander("Document-term matrix"):
            st.dataframe(result["matrix"], width="stretch")
            st.caption("Preview of the first 20 nonblank comments and 25 most frequent terms. Vocabulary is capped at 2,000 words and bigrams.")
        if "Rating" in documents and documents.Rating.notna().any():
            measure = st.selectbox("Compare by rating", ["Compound sentiment", "Words"])
            st.altair_chart(alt.Chart(documents.dropna(subset=["Rating"])).mark_boxplot(color="#603f8d").encode(
                x="Rating:O", y=alt.Y(f"{measure}:Q"), tooltip=["Rating:Q"]
            ), width="stretch")
        with st.expander("Scored comments and review lengths"):
            st.dataframe(documents, hide_index=True, width="stretch")
        st.markdown("**Model Summary**")
        counts = documents.Sentiment.value_counts()
        st.write(f"Of {len(documents):,} analyzed comments, {counts.get('Positive', 0):,} are positive, "
                 f"{counts.get('Negative', 0):,} negative, and {counts.get('Neutral', 0):,} neutral. "
                 f"Average length is {documents.Words.mean():.1f} words. These labels come from the local VADER lexicon.")
    else:
        empty_result(result_panel, "Choose a text column and click Analyze text. You can use the labeled synthetic sample without an upload.")
