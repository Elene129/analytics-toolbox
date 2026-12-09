import warnings

import altair as alt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
from theory import render_theory
from ai_context import publish, publish_logistic, cohort_signature, class_label
from results_view import result_card, empty_result, confusion_finding
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from data import clean_labels, numeric_values, predictor_columns


TELCO_PREDICTORS = ("tenure", "MonthlyCharges", "Contract", "InternetService")


def fit_classifier(features: pd.DataFrame, outcome: pd.Series, positive: str) -> dict:
    names = features.columns.tolist()
    features = features.copy()
    features.columns = range(len(names))
    numeric = []
    for column in features:
        converted = numeric_values(features[column])
        if converted is not None:
            features[column] = converted
            numeric.append(column)
        else:
            labels = clean_labels(features[column]).astype(object)
            features[column] = labels.where(labels.notna(), np.nan)
    categorical = [column for column in features if column not in numeric]
    y = outcome.eq(positive).astype(int)
    if len(y) < 10 or y.value_counts().min() < 3:
        raise ValueError("Use at least ten labeled rows and three rows in each outcome class.")
    x_train, x_test, y_train, y_test = train_test_split(
        features, y, test_size=0.2, random_state=42, stratify=y
    )
    if min(y_train.nunique(), y_test.nunique()) < 2:
        raise ValueError("Both classes must appear in the training and test sets.")
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
        ), numeric),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
        ), categorical),
    ])
    train = preprocessing.fit_transform(x_train)
    test = preprocessing.transform(x_test)
    design = np.column_stack([np.ones(len(train)), train])
    if design.shape[1] >= len(train) or np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Remove constant or redundant predictors, or use more training rows.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerfectSeparationWarning)
        fitted = sm.GLM(y_train.to_numpy(), design, family=sm.families.Binomial()).fit(maxiter=200)
    if not fitted.converged or not np.isfinite(fitted.params).all():
        raise ValueError("The maximum-likelihood fit did not converge. Try fewer predictors.")
    probabilities = fitted.predict(np.column_stack([np.ones(len(test)), test]))
    intercept, coefficients = describe_equation(
        preprocessing, fitted.params[1:], float(fitted.params[0]), names, numeric, categorical
    )
    coefficients["Odds ratio"] = np.exp(np.clip(coefficients["Coefficient"], -700, 700))
    coefficients["Change in odds (%)"] = (coefficients["Odds ratio"] - 1) * 100
    negative = outcome[outcome.ne(positive)].iloc[0]
    return {
        "training_rows": len(y_train), "test_rows": len(y_test),
        "train_indices": x_train.index.to_numpy(), "test_indices": x_test.index.to_numpy(),
        "prevalence": float(y_train.mean()), "actual": y_test.to_numpy(),
        "probabilities": probabilities, "positive": positive, "negative": negative,
        "intercept": intercept, "coefficients": coefficients,
        "deviance": float(fitted.deviance), "aic": float(fitted.aic),
        "bic": float(-2 * fitted.llf + len(fitted.params) * np.log(len(y_train))),
        "parameters": len(fitted.params), "auc": float(roc_auc_score(y_test, probabilities)),
    }


def describe_equation(preprocessing, weights, intercept, names, numeric, categorical):
    terms = []
    if numeric:
        scaler = preprocessing.named_transformers_["numeric"].named_steps["standardscaler"]
        slopes = weights[:len(numeric)] / scaler.scale_
        intercept -= float(slopes @ scaler.mean_)
        terms.extend((names[column], None, None, float(weight)) for column, weight in zip(numeric, slopes))
    if categorical:
        encoder = preprocessing.named_transformers_["categorical"].named_steps["onehotencoder"]
        offset = len(numeric)
        for column, categories in zip(categorical, encoder.categories_):
            terms.append((names[column], str(categories[0]), str(categories[0]), 0.0))
            for category in categories[1:]:
                terms.append((names[column], str(category), str(categories[0]), float(weights[offset])))
                offset += 1
    return intercept, pd.DataFrame(terms, columns=["Predictor", "Category", "Reference category", "Coefficient"])


def cutoff_metrics(result: dict, cutoff: float) -> dict:
    predictions = result["probabilities"] >= cutoff
    tn, fp, fn, tp = confusion_matrix(result["actual"], predictions, labels=[0, 1]).ravel()
    negative, positive = tn + fp, fn + tp
    def divide(value, total):
        return float(value / total) if total else np.nan
    return {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Accuracy": divide(tn + tp, negative + positive),
        "Misclassification": divide(fp + fn, negative + positive),
        "Precision": divide(tp, tp + fp), "Recall / TPR": divide(tp, positive),
        "TNR": divide(tn, negative), "FPR": divide(fp, negative), "FNR": divide(fn, positive),
    }


def render_equation(
    outcome_column, positive: str, intercept: float, coefficients: pd.DataFrame
) -> None:
    st.markdown("**Fitted equation**")
    st.text(f"p is the estimated probability that {outcome_column} = {positive}.")
    equation = [f"z = log(p / (1 - p)) = {intercept:.6g}"]
    for predictor, category, reference, weight in coefficients.iloc[:, :4].itertuples(index=False, name=None):
        if pd.isna(category):
            term = repr(predictor)
        elif category != reference:
            term = f"I({predictor!r} = {category!r})"
        else:
            continue
        sign = "+" if weight >= 0 else "-"
        equation.append(f"    {sign} {abs(weight):.6g} × {term}")

    with st.expander("How it works · fitted equation"):
        st.code("\n".join(equation), language=None)
        st.latex(r"p = \frac{1}{1 + e^{-z}}")
        st.caption(
            "I(condition) equals 1 when true and 0 otherwise. "
            "Missing inputs use training medians or the most frequent training categories. "
            "Coefficients are rounded for display."
        )
    st.markdown("**Coefficients and slopes**")
    st.dataframe(
        coefficients, hide_index=True, width="stretch",
        column_config={"Coefficient": st.column_config.NumberColumn(format="%.6g")},
    )
    st.caption(
        "Holding the other predictors fixed, each numeric slope gives the change in log-odds "
        "for a one-unit increase in the original units. Each category coefficient compares "
        "that category with its reference. The intercept is the log-odds at zero for all "
        "numeric predictors and at the reference for each category."
    )


def chi_square_summary(features: pd.DataFrame, outcome: pd.Series) -> pd.DataFrame:
    results = []
    for predictor, values in features.items():
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            groups = values.replace([float("-inf"), float("inf")], float("nan"))
            grouping = "Distinct values"
            if groups.nunique() > 4:
                groups = pd.qcut(groups, q=4, duplicates="drop")
                grouping = "Quantile groups"
        else:
            groups = clean_labels(values)
            grouping = "Categories"

        counts = pd.crosstab(groups, outcome)
        rows_used = int(counts.to_numpy().sum())
        result = {
            "Predictor": str(predictor),
            "Grouping": grouping,
            "Rows used": rows_used,
            "χ²": None,
            "df": None,
            "p-value": None,
            "Takeaway": "Too few groups or outcomes",
        }
        if min(counts.shape) >= 2:
            test = chi2_contingency(counts, correction=False)
            if (test.expected_freq < 5).any():
                takeaway = "Use caution: small groups"
            elif test.pvalue < 0.05:
                takeaway = "Evidence of association"
            else:
                takeaway = "No clear evidence"
            result.update({
                "χ²": test.statistic,
                "df": test.dof,
                "p-value": test.pvalue,
                "Takeaway": takeaway,
            })
        results.append(result)
    return pd.DataFrame(results)


def render_logistic_regression(table, source, result_panel=None):
    if result_panel is None:
        st.subheader("Logistic Regression")
    render_theory("logistic")
    if table is None:
        empty_result(result_panel, "Upload data and fit a binary-outcome model to see its held-out performance.")
        st.info("Upload a CSV or Excel file in the sidebar.")
        return
    binary = [column for column in table if clean_labels(table[column]).nunique() == 2]
    if not binary:
        st.info("Choose a dataset with a two-value outcome.")
        return
    target = st.selectbox("Outcome", binary, index=binary.index("Churn") if "Churn" in binary else 0,
                          key="regression_outcome")
    outcome = clean_labels(table[target]).dropna()
    classes = sorted(outcome.unique().tolist())
    default = next((label for label in classes if label.casefold() in {"yes", "1", "true"}), classes[-1])
    positive = st.selectbox("Positive class", classes, index=classes.index(default))
    options = predictor_columns(table, target)
    predictors = st.multiselect("Predictors", options,
        default=[column for column in TELCO_PREDICTORS if column in options] if target == "Churn" else [])
    st.caption("IDs, direct copies of a binary outcome, and named churn outcome fields are excluded. Check that each remaining input is known before the outcome occurs.")
    settings = (source, target, positive, tuple(predictors))
    if st.button("Fit logistic regression", disabled=not predictors, type="primary"):
        st.session_state.pop("classifier_fit", None)
        try:
            result = fit_classifier(table.loc[outcome.index, predictors], outcome, positive)
        except (ValueError, np.linalg.LinAlgError, PerfectSeparationWarning) as error:
            st.error(f"Could not fit the model. {error}")
            return
        result.update(outcome=target, excluded=len(table) - len(outcome))
        st.session_state.classifier_fit = (settings, result)
        st.session_state["churn_cutoff"] = 0.5
        cohort = (source, target, positive)
        history = st.session_state.get("classifier_comparisons", {})
        history.setdefault(cohort, {})[tuple(predictors)] = {
            "Predictors": ", ".join(predictors), "Training rows": result["training_rows"],
            "Parameters": result["parameters"], "Residual deviance": result["deviance"],
            "AIC": result["aic"], "BIC": result["bic"],
        }
        st.session_state.classifier_comparisons = history
        cohorts = st.session_state.setdefault("classifier_comparison_cohorts", {})
        cohorts.setdefault(cohort, {})[tuple(predictors)] = cohort_signature(result["train_indices"])
    if predictors:
        with st.expander("Chi-square screening"):
            st.dataframe(chi_square_summary(table.loc[outcome.index, predictors], outcome),
                         hide_index=True, width="stretch")
            st.caption("Individual unadjusted tests. Numeric inputs use quartile groups. Small expected counts weaken the approximation.")
    saved = st.session_state.get("classifier_fit")
    if saved is None or saved[0] != settings:
        empty_result(result_panel, "Choose the outcome and predictors, then click Fit logistic regression. Old settings are not shown as current results.")
        return
    result = saved[1]
    publish_logistic(settings, result)
    auc = result["auc"]
    result_card(result_panel, "logistic", f"Test AUC is {auc:.3f} for {target} = {positive}",
                "AUC describes how well the model ranks positive cases above negative cases. A random ranking has an AUC of 0.50; it does not tell you how many positives a cutoff will catch.",
                metrics=[("Test AUC", f"{auc:.3f}"), ("Held-out rows", f"{result['test_rows']:,}"), ("Training rows", f"{result['training_rows']:,}")],
                scope=f"Outcome: {target} · positive class: {positive} · held-out evaluation",
                caution="Open Confusion Matrix to see missed positives and false alarms. Predictive association does not establish causation.")
    with result_panel if result_panel is not None else st.container():
        render_roc(result)
    with st.expander("Coefficients, equation & training-fit comparisons"):
        render_equation(target, positive, result["intercept"], result["coefficients"])
        with st.expander("Comparable models on the same training rows"):
            history = st.session_state.get("classifier_comparisons", {}).get((source, target, positive), {})
            st.dataframe(pd.DataFrame(history.values()), hide_index=True, width="stretch")
            signatures = st.session_state.get("classifier_comparison_cohorts", {}).get((source, target, positive), {})
            if len(history) >= 2 and all(signatures.get(key) == cohort_signature(result["train_indices"]) for key in history):
                comparison_rows = [{"model": f"Model {position+1}", "predictors": list(key),
                                    **{field: values[field] for field in ["Training rows", "Parameters", "Residual deviance", "AIC", "BIC"]}}
                                   for position, (key, values) in enumerate(history.items())]
                publish("logistic_comparison", [target, *{column for key in history for column in key}],
                        {"outcome": target, "positive_class": class_label(positive), "same_training_rows": True,
                         "models": comparison_rows[:12], "models_omitted": max(0, len(comparison_rows)-12),
                         "comparison_basis": "Training deviance/AIC/BIC, not held-out prediction error"})
    st.caption("Open Confusion Matrix to choose a cutoff and compare retention costs.")
    return result


def render_confusion_matrix(result, result_panel=None):
    if result_panel is None:
        st.subheader("Confusion Matrix")
    render_theory("confusion")
    if result is None:
        empty_result(result_panel, "First fit a model in Logistic Regression. Its held-out prediction errors will appear here.")
        st.info("Fit a model in Logistic Regression to see its test results here.")
        return
    st.caption(f"Outcome {result['outcome']} · Positive class {result['positive']} · Training {result['training_rows']:,} · Test {result['test_rows']:,} · Blank outcomes excluded {result['excluded']:,}")
    preset = st.radio("Cutoff preset", ["0.50", "Training prevalence", "Custom"], horizontal=True)
    if preset == "0.50":
        cutoff = 0.5
    elif preset == "Training prevalence":
        cutoff = result["prevalence"]
    else:
        cutoff = st.slider("Probability cutoff", 0.0, 1.0, 0.5, 0.01, key="churn_cutoff")
    st.caption(f"Selected cutoff {cutoff:.4f}. A probability at or above this cutoff is flagged. Training prevalence is {result['prevalence']:.4f}.")
    metrics = cutoff_metrics(result, cutoff)
    headline, explanation = confusion_finding(metrics)
    result_card(result_panel, "confusion", headline, explanation,
                metrics=[("Caught positives · TP", f"{metrics['TP']:,}"), ("Missed positives · FN", f"{metrics['FN']:,}"),
                         ("False alarms · FP", f"{metrics['FP']:,}"), ("Correct negatives · TN", f"{metrics['TN']:,}")],
                scope=f"{result['outcome']} · positive = {result['positive']} · cutoff {cutoff:.2f} · {result['test_rows']:,} test rows",
                caution="Precision uses flagged rows; recall uses actual positives. Accuracy alone can hide missed positives.")
    with st.expander("Detailed classification rates"):
        for names in [["Accuracy", "Misclassification", "Precision", "Recall / TPR"], ["TNR", "FPR", "FNR"]]:
            columns = st.columns(len(names))
            for column, name in zip(columns, names):
                value = metrics[name]
                column.metric(name, f"{value:.1%}" if np.isfinite(value) else "N/A")
    actual = [f"Actual {result['negative']}", f"Actual {result['positive']}"]
    predicted = [f"Predicted {result['negative']}", f"Predicted {result['positive']}"]
    counts = [metrics[name] for name in ["TN", "FP", "FN", "TP"]]
    denominators = [counts[0] + counts[1]] * 2 + [counts[2] + counts[3]] * 2
    rates = [count / total if total else np.nan for count, total in zip(counts, denominators)]
    cells = pd.DataFrame({
        "Actual": [actual[0], actual[0], actual[1], actual[1]],
        "Predicted": predicted * 2, "Result": ["TN", "FP", "FN", "TP"],
        "Count": counts, "Rate": rates,
        "Label": [f"{name} · {count:,}\n{rate:.1%} of actual class" if np.isfinite(rate) else f"{name} · {count:,}\nRate unavailable"
                  for name, count, rate in zip(["TN", "FP", "FN", "TP"], counts, rates)],
        "Result type": ["Correct", "Error", "Error", "Correct"],
        "Meaning": ["Correct negative", "False alarm", "Missed positive", "Correct positive"],
    })
    base = alt.Chart(cells).encode(
        x=alt.X("Predicted:N", sort=predicted, axis=alt.Axis(labelAngle=0), title=None),
        y=alt.Y("Actual:N", sort=actual, title=None),
        tooltip=["Result:N", "Meaning:N", "Count:Q", alt.Tooltip("Rate:Q", format=".1%")])
    squares = base.mark_rect(cornerRadius=5).encode(
        color=alt.Color("Result type:N", scale=alt.Scale(domain=["Correct", "Error"], range=["#e1eee8", "#f5e0e8"]), legend=alt.Legend(title=None, orient="bottom")))
    labels = base.mark_text(fontSize=14, lineBreak="\n", lineHeight=23, color="#34263f").encode(text="Label:N")
    with result_panel if result_panel is not None else st.container():
        st.altair_chart((squares + labels).properties(height=230), width="stretch")
        st.caption("Green cells are correct predictions; rose cells are mistakes. Percentages use each actual class as the denominator.")
    st.dataframe(cells[["Result", "Count", "Rate"]], hide_index=True, width="stretch",
                 column_config={"Rate": st.column_config.NumberColumn(format="percent")})
    st.caption("Percentages use each actual class as the denominator. TN + FP and FN + TP each total 100% within their actual class.")
    with st.expander("ROC curve & ranking performance"):
        render_roc(result, metrics)
    render_retention(result, cutoff, metrics)


def roc_chart(result, metrics=None):
    fpr, tpr, _ = roc_curve(result["actual"], result["probabilities"])
    axes = dict(
        x=alt.X("FPR:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"), title="False alarms among actual negatives (FPR)"),
        y=alt.Y("TPR:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"), title="Caught positives among actual positives (recall)"),
    )
    curve = alt.Chart(pd.DataFrame({"FPR": fpr, "TPR": tpr})).mark_line(color="#603f8d", strokeWidth=3).encode(
        **axes, tooltip=[alt.Tooltip("FPR:Q", format=".1%"), alt.Tooltip("TPR:Q", format=".1%")])
    chance = alt.Chart(pd.DataFrame({"FPR": [0, 1], "TPR": [0, 1]})).mark_line(
        color="#94879e", strokeDash=[6, 5]).encode(**axes)
    chart = chance + curve
    if metrics is not None:
        point = alt.Chart(pd.DataFrame({"FPR": [metrics["FPR"]], "TPR": [metrics["Recall / TPR"]]})).mark_point(
            color="#bd4a76", filled=True, size=100).encode(**axes, tooltip=[alt.Tooltip("FPR:Q", format=".1%"), alt.Tooltip("TPR:Q", format=".1%")])
        chart += point
    return chart.properties(height=320)


def render_roc(result, metrics=None):
    st.markdown(f"**ROC curve · Test AUC {result['auc']:.3f}**")
    st.altair_chart(roc_chart(result, metrics), width="stretch")
    st.caption("Purple: model across probability cutoffs. Dashed diagonal: random ranking (AUC 0.50). Closer to the upper-left means more positives caught with fewer false alarms.")
    st.write(f"AUC {result['auc']:.3f} means an estimated {result['auc']:.1%} chance that a randomly chosen positive test case receives a higher score than a randomly chosen negative (ties count half). This is not the percentage of correct predictions.")
    if metrics is not None:
        st.caption("The rose point marks your selected cutoff. Moving the cutoff changes that point, not the fitted model's ROC curve or AUC.")


def render_retention(result, cutoff, metrics):
    st.subheader("Retention Decision")
    first, second = st.columns(2)
    fp_cost = first.number_input("Cost per false positive ($)", min_value=0.0, value=1.0, step=0.5)
    fn_cost = second.number_input("Cost per false negative ($)", min_value=0.0, value=5.0, step=0.5)
    rows = []
    for name, value in [("Selected", cutoff), ("0.50", 0.5), ("Training prevalence", result["prevalence"])]:
        counts = cutoff_metrics(result, value)
        rows.append({"Policy": name, "Cutoff": value, "Flagged": counts["TP"] + counts["FP"],
                     "Churners caught": counts["TP"], "Churners missed": counts["FN"],
                     "FP": counts["FP"], "Estimated cost ($)": counts["FP"] * fp_cost + counts["FN"] * fn_cost})
    comparison = pd.DataFrame(rows)
    st.dataframe(comparison, hide_index=True, width="stretch",
                 column_config={"Cutoff": st.column_config.NumberColumn(format="%.4f"),
                                "Estimated cost ($)": st.column_config.NumberColumn(format="$%.2f")})
    grid = []
    for value in np.linspace(0, 1, 101):
        counts = cutoff_metrics(result, value)
        grid.append({"Cutoff": value, "Cost": counts["FP"] * fp_cost + counts["FN"] * fn_cost})
    curve = alt.Chart(pd.DataFrame(grid)).mark_line(color="#603f8d").encode(
        x="Cutoff:Q", y=alt.Y("Cost:Q", title="Estimated test cost ($)"), tooltip=["Cutoff:Q", "Cost:Q"])
    marker = alt.Chart(pd.DataFrame({"Cutoff": [cutoff], "Cost": [comparison.iloc[0]["Estimated cost ($)"]]})).mark_point(
        filled=True, size=90, color="#bd4a76").encode(x="Cutoff:Q", y="Cost:Q")
    st.altair_chart((curve + marker).properties(height=230), width="stretch")
    selected, baseline = comparison.iloc[0], comparison.iloc[1]
    publish("confusion", [result["outcome"]], {"outcome": result["outcome"],
            "positive_class": class_label(result["positive"]), "test_rows": result["test_rows"],
            "cutoff": cutoff, "training_prevalence": result["prevalence"], "test_auc": result["auc"],
            "metrics": metrics, "false_positive_cost": fp_cost, "false_negative_cost": fn_cost,
            "policy_comparison": comparison.rename(columns={"Churners caught": "Actual positives caught", "Churners missed": "Actual positives missed"}).to_dict("records"),
            "costs_are_assumptions": True})
    st.markdown("**Model Summary**")
    st.write(
        f"At cutoff {cutoff:.4f}, the model flags {int(selected['Flagged']):,} of {result['test_rows']:,} test rows. "
        f"It catches {metrics['TP']:,} actual positives and misses {metrics['FN']:,}, with {metrics['FP']:,} false alarms. "
        f"At USD {fp_cost:.2f} per false positive and USD {fn_cost:.2f} per false negative, the estimated cost is "
        f"USD {selected['Estimated cost ($)']:,.2f}. At 0.50, it catches {int(baseline['Churners caught']):,}, "
        f"misses {int(baseline['Churners missed']):,}, and costs USD {baseline['Estimated cost ($)']:,.2f}. "
        f"The selected policy changes cost by USD {selected['Estimated cost ($)'] - baseline['Estimated cost ($)']:,.2f}."
    )
    st.caption("Calculated locally. Example costs are editable assumptions. The cost curve describes this test set and supplies no recommended cutoff.")
