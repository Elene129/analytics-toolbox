import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from theory import render_theory
from ai_context import publish_segments
from results_view import result_card, empty_result, labeled_bars
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from data import clean_labels, numeric_values, predictor_columns


def fit_segments(table: pd.DataFrame, columns: list[str], clusters: int) -> dict:
    values = pd.DataFrame({column: numeric_values(table[column]) for column in columns})
    values = values.loc[values.notna().any(axis=1)]
    if len(values) < clusters or any(values[column].nunique() < 2 for column in columns):
        raise ValueError("Choose varying numeric features and at least as many usable rows as clusters.")
    imputer = SimpleImputer(strategy="median")
    complete = imputer.fit_transform(values)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(complete)
    distinct = len(np.unique(scaled, axis=0))
    if distinct < clusters:
        raise ValueError("There are fewer distinct profiles than requested clusters.")
    elbow = []
    fitted = None
    for count in range(1, min(10, distinct, len(values)) + 1):
        model = KMeans(n_clusters=count, n_init=10, random_state=42).fit(scaled)
        elbow.append({"Clusters": count, "Within-cluster SS": model.inertia_})
        if count == clusters:
            fitted = model
    labels = pd.Series(fitted.labels_ + 1, index=values.index, name="Segment")
    profiles = pd.DataFrame(complete, columns=columns, index=values.index)
    profiles["Segment"] = labels
    means = profiles.groupby("Segment")[columns].mean()
    means.insert(0, "Customers", labels.value_counts().sort_index())
    if "Churn" in table:
        churn = clean_labels(table.loc[values.index, "Churn"]).str.casefold()
        valid = churn.isin(["yes", "no"])
        rates = churn.eq("yes").where(valid).groupby(labels).mean()
        means["Churn rate"] = rates
    return {"scaled": scaled, "indices": values.index.to_numpy(), "labels": labels,
            "elbow": pd.DataFrame(elbow), "profiles": means, "excluded": len(table) - len(values)}


def similar_profiles(vectors: np.ndarray, query: int, metric: str) -> np.ndarray:
    distances = pairwise_distances(vectors[query:query + 1], vectors, metric=metric)[0]
    distances[query] = np.inf
    return distances


def render_segments(table, source, result_panel=None):
    if result_panel is None:
        st.subheader("Segments & Similarity")
    render_theory("segments")
    if table is None:
        empty_result(result_panel, "Upload customer profiles, choose numeric features, and click Build segments.")
        st.info("Upload customer data in the sidebar.")
        return
    allowed = predictor_columns(table, "Churn" if "Churn" in table else None)
    numeric = [column for column in allowed if numeric_values(table[column]) is not None
               and "churn" not in str(column).casefold() and str(column).casefold() not in {"id", "customerid"}]
    if not numeric:
        st.info("Choose a dataset with numeric customer-profile features.")
        return
    columns = st.multiselect("Clustering features", numeric,
        default=[column for column in ("tenure", "MonthlyCharges", "TotalCharges") if column in numeric],
        key="segment_features")
    clusters = st.slider("Number of segments", 2, 8, 3)
    settings = (source, tuple(columns), clusters)
    if st.button("Build segments", disabled=not columns):
        st.session_state.pop("segments_fit", None)
        try:
            result = fit_segments(table, columns, clusters)
        except ValueError as error:
            st.error(str(error))
            return
        st.session_state.segments_fit = (settings, result)
    saved = st.session_state.get("segments_fit")
    if saved and saved[0] == settings:
        result = saved[1]
        publish_segments(settings, result)
        profiles = result["profiles"].reset_index()
        largest = profiles.loc[profiles.Customers.idxmax()]
        body = f"The largest group contains {int(largest.Customers):,} of {len(result['indices']):,} profiled rows ({largest.Customers / len(result['indices']):.1%})."
        if "Churn rate" in profiles and profiles["Churn rate"].notna().any():
            highest = profiles.loc[profiles["Churn rate"].idxmax()]
            body += f" Segment {int(highest.Segment)} has the highest observed churn rate ({highest['Churn rate']:.1%}); its size is {int(highest.Customers):,}."
        result_card(result_panel, "segments", f"{clusters} segments found; largest is Segment {int(largest.Segment)}", body,
                    metrics=[("Segments", str(clusters)), ("Profiled rows", f"{len(result['indices']):,}"), ("Features", str(len(columns)))],
                    scope="Current shared dataset · selected numeric profile features",
                    caution="Groups are descriptive. Churn is excluded from clustering inputs and any group churn rates are measured afterwards.")
        with result_panel if result_panel is not None else st.container():
            st.markdown("**How large is each segment?**")
            chart_profiles = profiles.assign(Segment=profiles.Segment.map(lambda value: f"Segment {value}"))
            st.altair_chart(labeled_bars(chart_profiles, "Segment", "Customers", title="Customers in segment"), width="stretch")
        st.caption(f"Rows segmented {len(result['indices']):,} · All-missing profiles excluded {result['excluded']:,}")
        with st.expander("Segment profiles & clustering diagnostics"):
            st.markdown("**Segment profiles · means in original units**")
            st.dataframe(result["profiles"], width="stretch",
                         column_config={"Churn rate": st.column_config.NumberColumn(format="percent")})
            st.altair_chart(alt.Chart(result["elbow"]).mark_line(point=True, color="#603f8d").encode(
                x=alt.X("Clusters:Q", axis=alt.Axis(tickMinStep=1)), y="Within-cluster SS:Q"
            ), width="stretch")
            st.markdown("**Model Summary**")
            st.write(f"K-means formed {clusters} segments from {len(columns)} standardized features. "
                     "The table describes typical feature values. Churn rates summarize observed labels after clustering.")
    else:
        empty_result(result_panel, "Choose numeric profile features and click Build segments to see group sizes and the main finding.")
    render_similarity(table, numeric)
    render_collaborative()


def render_similarity(table, numeric):
    with st.expander("Find similar customers"):
        columns = st.multiselect("Similarity profile features", numeric,
                                default=numeric[:2], key="similarity_features")
        metric = st.selectbox("Similarity method", ["Euclidean", "Manhattan", "Cosine", "Jaccard services"])
        query = st.number_input("Customer row number (starting at 1)", min_value=1,
                                max_value=max(1, len(table)), value=1)
        if table.empty or not columns:
            return
        if st.button("Find similar profiles"):
            if metric == "Jaccard services":
                service_columns = [column for column in table
                    if str(column) not in {"Churn", "gender", "Partner", "Dependents", "PaperlessBilling"}
                    and set(clean_labels(table[column]).dropna().str.casefold()) <= {"yes", "no", "no internet service", "no phone service"}]
                if not service_columns:
                    st.info("Jaccard needs service columns with Yes/No membership values.")
                    return
                vectors = np.column_stack([clean_labels(table[column]).str.casefold().eq("yes").fillna(False)
                                           for column in service_columns]).astype(bool)
                st.caption("Service set uses " + ", ".join(service_columns) + ".")
                if not vectors[query - 1].any():
                    st.info("This customer has an empty service set. Choose a customer with at least one service.")
                    return
                distances = similar_profiles(vectors, query - 1, "jaccard")
                score = "Jaccard similarity"
            else:
                values = pd.DataFrame({column: numeric_values(table[column]) for column in columns})
                if values.iloc[query - 1].isna().all() or values.notna().any().eq(False).any():
                    st.info("Choose features and a query row with usable numeric values.")
                    return
                complete = SimpleImputer(strategy="median").fit_transform(values)
                scaler = StandardScaler()
                vectors = scaler.fit_transform(complete)
                if metric == "Cosine":
                    # Profiles are scaled by standard deviations without centering to retain meaningful vector direction.
                    vectors = complete / scaler.scale_
                    if np.linalg.norm(vectors[query - 1]) == 0:
                        st.info("Cosine similarity is undefined for the zero vector.")
                        return
                distances = similar_profiles(vectors, query - 1, metric.lower())
                score = "Cosine similarity" if metric == "Cosine" else "Distance"
            nearest = np.argsort(distances)[:min(5, len(table) - 1)]
            nearest = nearest[np.isfinite(distances[nearest])]
            display = table.iloc[nearest][columns].copy()
            display.insert(0, "Customer row", nearest + 1)
            display.insert(1, score, 1 - distances[nearest] if "similarity" in score else distances[nearest])
            st.dataframe(display, hide_index=True, width="stretch")
            st.caption("Smaller distances or larger similarities indicate closer profiles. The query row is excluded.")


def render_collaborative():
    with st.expander("Collaborative filtering · optional interaction data"):
        upload = st.file_uploader("Upload user-item interactions (CSV)", type=["csv"], key="interaction_upload")
        if upload is None:
            st.info("Upload user-item interactions to enable collaborative filtering.")
            return
        try:
            interactions = pd.read_csv(upload)
        except (ValueError, OSError):
            st.error("The interaction file could not be read.")
            return
        if len(interactions.columns) < 2:
            st.info("Provide at least a user column and an item column.")
            return
        user_column = st.selectbox("User column", interactions.columns)
        item_column = st.selectbox("Item column", interactions.columns, index=1)
        if user_column == item_column:
            st.info("Choose different user and item columns.")
            return
        pairs = interactions[[user_column, item_column]].dropna().astype(str).drop_duplicates()
        if pairs.empty:
            st.info("No complete user-item interactions were found.")
            return
        user = st.selectbox("User for recommendations", sorted(pairs[user_column].unique()))
        if st.button("Recommend from interactions"):
            owned = set(pairs.loc[pairs[user_column].eq(user), item_column])
            peers = pairs.loc[pairs[item_column].isin(owned), user_column].unique()
            candidates = pairs[pairs[user_column].isin(peers) & ~pairs[item_column].isin(owned)]
            scores = candidates[item_column].value_counts().head(10).rename_axis("Item").reset_index(name="Similar users using item")
            st.dataframe(scores, hide_index=True, width="stretch")
            st.caption("Recommends unseen items used by people who share at least one of this user's items.")
