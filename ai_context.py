"""Allowlisted aggregate snapshots for optional AI actions; never raw model objects."""

import hashlib
import json
import math

import numpy as np
import pandas as pd
import streamlit as st


RESULTS = {
    "overview": ("Data quality overview", "Data Overview", "Upload a CSV or Excel file in the sidebar."),
    "churn": ("Churn breakdown", "Customer Churn Explorer", "Choose a binary outcome and grouping."),
    "chi_square": ("Chi-square relationship test", "Customer Churn Explorer", "Choose a grouping with two groups and both outcome classes."),
    "linear": ("Linear regression", "Linear Regression", "Choose predictors and click Fit OLS model."),
    "logistic": ("Logistic regression", "Logistic Regression", "Choose predictors and click Fit logistic regression."),
    "confusion": ("Confusion matrix and retention costs", "Confusion Matrix", "First fit a model in Logistic Regression, then choose a cutoff."),
    "segments": ("Customer segments", "Segments & Similarity", "Choose features and click Build segments."),
    "sentiment": ("Sentiment analysis", "Text & Sentiment", "Choose a text column and click Analyze text; labeled samples also work."),
}
SAFE_LEVELS = {
    "contract": {"Month-to-month", "One year", "Two year"},
    "internetservice": {"DSL", "Fiber optic", "No"},
    "paymentmethod": {"Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"},
    "tenuregroup": {"0–12 months", "13–24 months", "25+ months"},
}


def private_field(column) -> bool:
    name = "".join(char for char in str(column).casefold() if char.isalnum())
    if name == "phoneservice":
        return False  # A service indicator, not a phone number; levels are still aliased.
    return name.endswith("id") or any(term in name for term in
        ("email", "phone", "address", "accountnumber", "socialsecurity", "ssn", "firstname", "lastname", "fullname", "customername")) or name == "name"


def safe_columns(columns) -> list[str]:
    return list(dict.fromkeys(str(column) for column in columns if not private_field(column) and len(str(column)) <= 120))[:60]


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.8g}") if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:160]
    raise TypeError("Only explicitly selected aggregate values may enter AI context.")


def begin_results() -> None:
    # Rebuilt from matching current settings on EVERY app run, before the AI panel.
    st.session_state.ai_results = {}


def publish(kind: str, columns, data: dict, legend: dict | None = None) -> None:
    if any(private_field(column) for column in columns):
        return
    registry = st.session_state.setdefault("ai_results", {})
    registry[kind] = {"columns": safe_columns(columns), "data": plain(data), "legend": legend or {}}


def category_label(column, value, legend: dict) -> str:
    name = "".join(char for char in str(column).casefold() if char.isalnum())
    text = str(value)
    if text in SAFE_LEVELS.get(name, set()):
        return text
    for alias, original in legend.items():
        if original == f"{column}: {text}":
            return alias
    alias = f"Category {len(legend) + 1}"
    legend[alias] = f"{column}: {text}"
    return alias


def class_label(value) -> str:
    text = str(value).strip()
    return text if text.casefold() in {"yes", "no", "true", "false", "0", "1", "0.0", "1.0"} else "selected positive class"


def coefficient_rows(frame, predictors, legend: dict, logistic=False) -> dict:
    rows = []
    def term_label(term):
        if term == "Intercept" or term in predictors:
            return term
        if " × " in term:
            return " × ".join(term_label(piece) for piece in term.split(" × "))
        column, separator, level = term.partition(" = ")
        if separator and column in predictors:
            return f"{column} = {category_label(column, level, legend)}"
        return category_label("coefficient term", term, legend)
    for index, row in frame.head(30).iterrows():
        if logistic:
            term = str(row["Predictor"])
            if pd.notna(row["Category"]):
                term += " = " + category_label(row["Predictor"], row["Category"], legend)
            item = {"term": term, "coefficient": row["Coefficient"], "odds_ratio": row["Odds ratio"],
                    "odds_change_percent": row["Change in odds (%)"]}
        else:
            item = {"term": term_label(str(row["Variable"])),
                    **{field: row[field] for field in ["Coefficient", "Standard error", "t-statistic", "p-value", "95% CI lower", "95% CI upper"]}}
        rows.append(item)
    return {"coefficients": rows, "coefficients_omitted": max(0, len(frame)-30)}


def publish_churn(result, outcome, positive, labels, group_by, filter_by, filter_value):
    columns = [outcome, group_by] + ([filter_by] if filter_by else [])
    legend = {}
    groups = []
    for row in result["groups"].itertuples():
        groups.append({"group": category_label(group_by, row.Group, legend),
                       "total_customers": row.total_customers, "churned_customers": row.churned_customers,
                       "valid_labels": row.valid_labels, "churn_rate": row.churn_rate, "difference_pp": row.difference_pp})
    context = {"outcome": outcome, "positive_class": class_label(positive), "group_by": group_by,
               "filter": {"column": filter_by, "value": category_label(filter_by, filter_value, legend)} if filter_by else None,
               "total_customers": result["total"], "valid_outcomes": result["valid_count"],
               "churned_customers": result["churn_count"], "overall_rate": result["overall_rate"], "groups": groups}
    if result["valid_count"]:
        publish("churn", columns, context, legend)
    test = result["test"]
    if test is not None:
        observed = result["observed"]
        rows = []
        for position, (group, values) in enumerate(observed.iterrows()):
            rows.append({"group": category_label(group_by, group, legend),
                         "observed": {"positive" if label == positive else "negative": count for label, count in values.items()},
                         "expected": {"positive" if label == positive else "negative": test.expected_freq[position, col] for col, label in enumerate(observed.columns)}})
        publish("chi_square", columns, {"outcome": outcome, "group_by": group_by, "filter": context["filter"],
                 "statistic": test.statistic, "degrees_of_freedom": test.dof, "p_value": test.pvalue,
                 "rows_used": int(observed.to_numpy().sum()), "expected_cells_below_five": int((test.expected_freq < 5).sum()),
                 "counts": rows, "missing_groups_excluded": True}, legend)


def publish_linear(settings, result):
    _, outcome, predictors, interaction = settings
    legend = {}
    publish("linear", [outcome, *predictors], {"outcome": outcome, "predictors": predictors,
        "interaction": interaction, "training_rows": result["rows"], "test_rows": result["test_rows"],
        **{field: result.get(field) for field in ["excluded", "r_squared", "adjusted_r_squared", "f_statistic", "f_pvalue", "training_mse", "test_mspe", "test_rmse", "test_r_squared"]},
        **coefficient_rows(result["coefficients"], predictors, legend)}, legend)


def publish_linear_comparison(settings, result):
    _, outcome, predictors, simple, interaction = settings
    same_rows = all(np.array_equal(model["test_indices"], result["test_indices"]) and
                    np.array_equal(model["train_indices"], result["train_indices"]) for model in result["models"].values())
    if not same_rows or not result["models"]:
        return
    publish("linear_comparison", [outcome, *predictors], {"outcome": outcome,
        "predictors": predictors, "simple_predictor": simple, "interaction": interaction,
        "same_training_and_test_rows": True, "training_rows": len(result["train_indices"]),
        "test_rows": len(result["test_indices"]), "training_mean_baseline": result["training_mean"],
        "models": result["comparison"].to_dict("records"), "unavailable_models": list(result["errors"])})


def publish_logistic(settings, result):
    _, target, positive, predictors = settings
    legend = {}
    publish("logistic", [target, *predictors], {"outcome": target, "positive_class": class_label(positive),
        "predictors": predictors, **{field: result[field] for field in ["training_rows", "test_rows", "excluded", "parameters", "deviance", "aic", "bic", "auc", "intercept"]},
        **coefficient_rows(result["coefficients"], predictors, legend, logistic=True)}, legend)


def cohort_signature(indices) -> str:
    # Internal equality check only: this fingerprint is NEVER included in a request.
    return hashlib.sha256(repr(list(indices)).encode()).hexdigest()


def publish_segments(settings, result):
    _, columns, count = settings
    profiles = result["profiles"].reset_index()
    publish("segments", columns, {"clusters": count, "features": columns,
        "rows_segmented": len(result["indices"]), "excluded": result["excluded"],
        "profiles": profiles.to_dict("records"), "elbow": result["elbow"].to_dict("records"),
        "churn_excluded_from_inputs": True})


def publish_sentiment(settings, result):
    source, text_column, rating = settings
    docs = result["documents"]
    publish("sentiment", [text_column] + ([rating] if rating != "None" else []), {
        "text_column": text_column, "rating_column": None if rating == "None" else rating,
        "scope": "synthetic sample comments" if source == "synthetic" else "separate comments upload",
        "comments_analyzed": len(docs), "blank_comments_excluded": result["excluded"],
        "sentiment_counts": {label: int(docs.Sentiment.eq(label).sum()) for label in ["Positive", "Negative", "Neutral"]},
        "mean_words": docs.Words.mean(), "mean_compound_sentiment": docs["Compound sentiment"].mean(),
        "raw_text_and_terms_not_shared": True})


def build_payload(action: str, selection: str, registry: dict) -> tuple[dict | None, str]:
    if action in {"summarize", "business_overview"}:
        completed = completed_summaries(registry)
        if not completed:
            return None, "Upload a dataset or run an analysis first. Text & Sentiment also offers labeled samples."
        return {"action": action, "completed_results": completed,
                "scope_note": "Each result has its own population, filters and evaluation scope. Separate comments are not linked to customer rows. Category aliases are local to each result. Cohorts across different analyses are not confirmed identical."}, ""
    if action in {"explain", "business"}:
        entry = registry.get(selection)
        if entry is None:
            _, tab, instruction = RESULTS[selection]
            return None, f"Visit {tab}: {instruction} Results using identifier-like fields stay local; choose another field if needed."
        if selection == "overview" and not entry["data"].get("row_count"):
            return None, "The uploaded file has no data rows. Upload a nonempty CSV or Excel file first."
        return {"action": action, "result": selection, "column_names": entry["columns"], "aggregates": entry["data"]}, ""
    if action == "compare":
        kind = "linear_comparison" if selection == "Linear regression" else "logistic_comparison"
        entry = registry.get(kind)
        if entry is None:
            instruction = ("Visit Linear Regression, select at least two predictors, and click Compare models." if kind == "linear_comparison" else
                           "Visit Logistic Regression and fit at least two predictor sets on the same outcome and training rows.")
            return None, instruction
        return {"action": action, "comparison": selection, "column_names": entry["columns"], "aggregates": entry["data"]}, ""
    if action != "suggest":
        raise ValueError("Unknown AI action.")
    profile = registry.get("overview")
    if profile is None:
        return None, "Upload a CSV or Excel file in the sidebar, then visit Data Overview to inspect its quality."
    if not profile["data"]["row_count"]:
        return None, "The uploaded file has no data rows. Upload a nonempty CSV or Excel file first."
    completed = [item for item in completed_summaries(registry) if item["result"] != "overview"]
    return {"action": action, "column_names": profile["columns"], "data_quality": profile["data"],
            "completed_results": completed, "available_actions": {
                "Data Overview": "Inspect missing values, distributions, and numeric relationships.",
                "Customer Churn Explorer": "Compare a binary outcome across categorical groups and test association.",
                "Linear Regression": "Fit a numeric outcome; compare simple, multiple, and interaction models on the same test rows.",
                "Logistic Regression": "Fit a two-value outcome with non-ID predictors available before the outcome.",
                "Confusion Matrix": "Evaluate an existing logistic model and compare cutoffs and example costs.",
                "Segments & Similarity": "Cluster at least two varying numeric profile features, excluding outcome fields.",
                "Text & Sentiment": "Analyze a separate comments upload or the labeled synthetic samples."}}, ""


def build_chat_payload(selection: str, registry: dict, comparison: str | None = None) -> tuple[dict | None, str]:
    """Reuse current snapshots; chat never reads or calculates individual rows."""
    if selection == "overall":
        payload, note = build_payload("summarize", "", registry)
        if payload is None:
            return None, note
        payload["action"] = "chat"
        payload["missing_results"] = [
            {"result": label, "tab": tab, "step": instruction}
            for kind, (label, tab, instruction) in RESULTS.items() if kind not in registry
        ]
        return payload, ""
    result, note = build_payload("explain", selection, registry)
    compared, compare_note = build_payload("compare", comparison, registry) if comparison else (None, "")
    if result is None and compared is None:
        return None, " ".join(item for item in (note, compare_note) if item)
    return {"action": "chat", "analysis": RESULTS[selection][0], "calculated_result": result,
            "model_comparison": compared,
            "missing_information": [item for item in (note, compare_note) if item]}, ""


def completed_summaries(registry: dict) -> list[dict]:
    """Compact summaries of existing aggregates, with an explicit scope per result."""
    fields = {
        "overview": ("row_count", "column_count", "duplicate_rows_beyond_first", "columns", "columns_not_shared", "missing_definition"),
        "churn": ("outcome", "positive_class", "group_by", "filter", "total_customers", "valid_outcomes", "churned_customers", "overall_rate"),
        "chi_square": ("outcome", "group_by", "filter", "statistic", "degrees_of_freedom", "p_value", "rows_used", "expected_cells_below_five", "missing_groups_excluded"),
        "linear": ("outcome", "predictors", "interaction", "training_rows", "test_rows", "excluded", "r_squared", "adjusted_r_squared", "f_statistic", "f_pvalue", "training_mse", "test_mspe", "test_rmse", "test_r_squared"),
        "linear_comparison": ("outcome", "predictors", "simple_predictor", "interaction", "same_training_and_test_rows", "training_rows", "test_rows", "training_mean_baseline", "models", "unavailable_models"),
        "logistic": ("outcome", "positive_class", "predictors", "training_rows", "test_rows", "excluded", "parameters", "deviance", "aic", "bic", "auc"),
        "logistic_comparison": ("outcome", "positive_class", "same_training_rows", "models", "models_omitted", "comparison_basis"),
        "confusion": ("outcome", "positive_class", "test_rows", "cutoff", "training_prevalence", "test_auc", "metrics", "false_positive_cost", "false_negative_cost", "policy_comparison", "costs_are_assumptions"),
        "segments": ("clusters", "features", "rows_segmented", "excluded", "profiles", "churn_excluded_from_inputs"),
        "sentiment": ("text_column", "rating_column", "scope", "comments_analyzed", "blank_comments_excluded", "sentiment_counts", "mean_words", "mean_compound_sentiment", "raw_text_and_terms_not_shared"),
    }
    scopes = {
        "overview": "Current shared dataset; quality aggregates only, not the selected column chart.",
        "churn": "Current shared dataset within the stated churn filters; rates use valid binary outcomes.",
        "chi_square": "Current churn grouping and filters; valid outcomes and nonmissing groups only.",
        "linear": "Standalone OLS fit; its own training and held-out rows, not confirmed equal to other fits.",
        "linear_comparison": "Compare only the models in this result: identical training and test rows are verified.",
        "logistic": "Current logistic fit; AUC is held-out performance, deviance/AIC/BIC describe training fit.",
        "logistic_comparison": "Compare training deviance/AIC/BIC only within this verified training cohort; no prediction-error comparison.",
        "confusion": "Current logistic held-out test rows and selected cutoff; editable costs are assumptions.",
        "segments": "Profile aggregates for the current segmentation; these are descriptive groups, not interventions.",
        "sentiment": "Separate comments upload or synthetic sample, as labeled; not linked to the shared customer dataset.",
    }
    summaries = []
    for kind, allowed in fields.items():
        entry = registry.get(kind)
        if entry is None:
            continue
        data = {key: entry["data"][key] for key in allowed if key in entry["data"]}
        if kind == "churn":
            groups = entry["data"].get("groups", [])
            rated = [row for row in groups if row.get("churn_rate") is not None]
            data["highest_rate_groups"] = [row for row in rated if row["churn_rate"] == max(item["churn_rate"] for item in rated)] if rated else []
            data["most_churned_groups"] = [row for row in groups if row["churned_customers"] == max(item["churned_customers"] for item in groups)] if groups else []
        summaries.append({"result": kind, "column_names": entry["columns"], "scope": scopes[kind], "summary": data})
    return summaries


def encoded_payload(payload: dict) -> str:
    encoded = json.dumps(plain(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > 18000:
        raise ValueError("This result is too large for the short-answer budget. Choose fewer predictors or a smaller grouping.")
    return encoded
