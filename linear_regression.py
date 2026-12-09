import altair as alt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
from theory import render_theory
from ai_context import publish_linear, publish_linear_comparison
from hashlib import sha256
from itertools import combinations
from sklearn.model_selection import train_test_split
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera

from data import clean_labels, numeric_values, predictor_columns
from results_view import result_card, empty_result, comparison_finding, labeled_bars


def fit_ols(table: pd.DataFrame, outcome: str, predictors: list[str],
            interaction: tuple[str, str] | None = None, test_fraction: float = 0.0,
            *, split_indices: tuple[pd.Index, pd.Index] | None = None) -> dict:
    if interaction and (len(set(interaction)) != 2 or not set(interaction).issubset(predictors)):
        raise ValueError("Choose two different selected predictors for the interaction.")
    response = numeric_values(table[outcome])
    if response is None:
        raise ValueError("Choose a numeric dependent variable.")
    inputs = pd.DataFrame(index=table.index)
    numeric = []
    for column in predictors:
        values = numeric_values(table[column])
        if values is None:
            inputs[column] = clean_labels(table[column])
        else:
            inputs[column] = values
            numeric.append(column)

    complete = response.notna() & inputs.notna().all(axis=1)
    inputs = inputs.loc[complete]
    response = response.loc[complete]
    all_rows = len(response)
    if response.nunique() < 2:
        raise ValueError("The dependent variable needs at least two different usable values.")

    constant = [column for column in predictors if inputs[column].nunique() < 2]
    if constant:
        raise ValueError(f"Remove predictors with no variation after missing rows are excluded: {', '.join(constant)}.")
    if split_indices is not None:
        train_index, test_index = (pd.Index(index) for index in split_indices)
        combined = train_index.append(test_index)
        if (not combined.is_unique or len(train_index) == 0 or len(combined) != len(response)
                or not combined.isin(response.index).all()):
            raise ValueError("Training and test rows must be a disjoint partition of the complete rows.")
    elif test_fraction:
        train_index, test_index = train_test_split(response.index, test_size=test_fraction, random_state=42)
    else:
        train_index, test_index = response.index, response.index[:0]
    parameter_count = 1 + sum(
        1 if column in numeric else inputs.loc[train_index, column].nunique() - 1 for column in predictors
    )
    if len(response) <= parameter_count:
        raise ValueError("Use more complete rows or fewer predictors and categories so residual degrees of freedom are positive.")
    design = pd.DataFrame({"Intercept": np.ones(len(response))}, index=response.index)
    terms = ["Intercept"]
    references = []
    bases = {}
    unknown_categories = 0
    for column in predictors:
        bases[column] = []
        if column in numeric:
            term = f"x{len(terms)}"
            design[term] = inputs[column]
            bases[column].append(term)
            terms.append(column)
        else:
            levels = sorted(inputs.loc[train_index, column].dropna().unique())
            if len(levels) < 2:
                raise ValueError(f"{column} has no variation in the training set. Remove it or use more rows.")
            reference = levels[0]
            unknown_categories += int((~inputs.loc[test_index, column].isin(levels)).sum())
            references.append(f"{column} = {reference}")
            for category in levels[1:]:
                term = f"x{len(terms)}"
                design[term] = inputs[column].eq(category).astype(float)
                bases[column].append(term)
                terms.append(f"{column} = {category}")

    if interaction:
        left, right = interaction
        for first in bases[left]:
            for second in bases[right]:
                design[f"x{len(terms)}"] = design[first] * design[second]
                terms.append(f"{terms[int(first[1:])]} × {terms[int(second[1:])]}")
    training_design = design.loc[train_index]
    training_response = response.loc[train_index]
    if training_response.nunique() < 2:
        raise ValueError("The training outcome has no variation. Use more rows or a different outcome.")
    if len(training_response) <= design.shape[1]:
        raise ValueError("Use more complete training rows or fewer predictors and interaction terms.")
    if np.linalg.matrix_rank(training_design.to_numpy()) < design.shape[1]:
        raise ValueError("Some predictors repeat the same information. Remove redundant predictors and fit again.")

    model = sm.OLS(training_response, training_design, missing="raise").fit()
    intervals = model.conf_int()
    coefficients = pd.DataFrame({
        "Term": ["Intercept", *design.columns[1:]],
        "Variable": terms,
        "Coefficient": model.params.to_numpy(),
        "Standard error": model.bse.to_numpy(),
        "t-statistic": model.tvalues.to_numpy(),
        "p-value": model.pvalues.to_numpy(),
        "95% CI lower": intervals.iloc[:, 0].to_numpy(),
        "95% CI upper": intervals.iloc[:, 1].to_numpy(),
    })
    points = pd.DataFrame({
        "Actual": training_response.to_numpy(),
        "Fitted": model.fittedvalues.to_numpy(),
        "Residual": model.resid.to_numpy(),
    })
    test_points = pd.DataFrame({
        "Actual": response.loc[test_index].to_numpy(),
        "Predicted": np.asarray(model.predict(design.loc[test_index])),
    }, index=test_index)
    test_metrics = prediction_metrics(test_points.Actual, test_points.Predicted)
    diagnostics = pd.DataFrame(columns=["Test", "Statistic", "p-value", "Interpretation"])
    if model.ssr > np.finfo(float).eps * float(training_response @ training_response):
        lm, lm_pvalue, _, _ = het_breuschpagan(model.resid, training_design)
        jb, jb_pvalue, _, _ = jarque_bera(model.resid)
        diagnostics = pd.DataFrame([
            ("Breusch–Pagan", lm, lm_pvalue,
             "Evidence of changing error variance" if lm_pvalue < 0.05 else "No clear evidence of changing error variance"),
            ("Jarque–Bera", jb, jb_pvalue,
             "Evidence of non-normal residuals" if jb_pvalue < 0.05 else "No clear evidence of non-normal residuals"),
        ], columns=diagnostics.columns)
    return {
        "rows": len(training_response),
        "test_rows": len(test_index),
        "train_indices": train_index.copy(), "test_indices": test_index.copy(),
        "test_points": test_points, "training_mean": float(training_response.mean()),
        "excluded": len(table) - all_rows,
        "unknown_categories": unknown_categories,
        "sse": float(model.ssr), "sst": float(model.centered_tss),
        "training_mse": float(model.ssr / len(training_response)),
        "test_mspe": test_metrics["mspe"], "test_rmse": test_metrics["rmse"],
        "test_r_squared": test_metrics["r_squared"],
        "simple": pd.DataFrame({"X": inputs.loc[train_index, predictors[0]],
                                "Actual": training_response, "Fitted": model.fittedvalues})
                  if len(predictors) == 1 and predictors[0] in numeric and not interaction else None,
        "r_squared": float(model.rsquared),
        "adjusted_r_squared": float(model.rsquared_adj),
        "f_statistic": float(model.fvalue),
        "f_pvalue": float(model.f_pvalue),
        "model_df": int(model.df_model),
        "residual_df": int(model.df_resid),
        "coefficients": coefficients,
        "references": references,
        "points": points,
        "diagnostics": diagnostics,
    }


def prediction_metrics(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if not len(actual):
        return {"mspe": np.nan, "rmse": np.nan, "r_squared": np.nan}
    errors = actual - predicted
    sse = float(errors @ errors)
    centered = actual - actual.mean()
    sst = float(centered @ centered)
    mspe = sse / len(actual)
    return {"mspe": mspe, "rmse": float(np.sqrt(mspe)),
            "r_squared": 1 - sse / sst if sst > 0 else np.nan}


def compare_ols_models(table: pd.DataFrame, outcome: str, predictors: list[str],
                       simple_predictor: str, interaction: tuple[str, str]) -> dict:
    """Fit nested OLS models on one complete cohort and one fixed split."""
    if len(set(predictors)) < 2 or simple_predictor not in predictors:
        raise ValueError("Select at least two predictors and choose one of them for the simple model.")
    if len(set(interaction)) != 2 or not set(interaction).issubset(predictors):
        raise ValueError("Choose two different selected predictors for the interaction.")
    working = table.reset_index(drop=True).copy()
    response = numeric_values(working[outcome])
    if response is None:
        raise ValueError("Choose a numeric dependent variable.")
    complete = response.notna()
    for column in predictors:
        values = numeric_values(working[column])
        complete &= (values if values is not None else clean_labels(working[column])).notna()
    cohort = working.loc[complete]
    if len(cohort) < 5:
        raise ValueError("Use at least five complete rows across the outcome and all selected predictors.")
    train_index, test_index = train_test_split(cohort.index, test_size=.2, random_state=42)
    y_train, y_test = response.loc[train_index], response.loc[test_index]
    if y_train.nunique() < 2:
        raise ValueError("The training outcome has no variation. Use more rows or a different outcome.")
    training_mean = float(y_train.mean())
    baseline_test = prediction_metrics(y_test, np.full(len(y_test), training_mean))
    baseline_mse = float(np.mean((y_train - training_mean) ** 2))
    rows = [{"Model": "Mean baseline", "Coefficients": 1, "Training MSE": baseline_mse,
             "Test MSPE": baseline_test["mspe"], "Test RMSE": baseline_test["rmse"],
             "Test R²": baseline_test["r_squared"],
             "MSPE reduction vs baseline (%)": 0.0 if baseline_test["mspe"] > 0 else np.nan}]
    models, errors = {}, {}
    specifications = [("Simple", [simple_predictor], None),
                      ("Multiple", predictors, None), ("Interaction", predictors, interaction)]
    for name, selected, pair in specifications:
        try:
            fitted = fit_ols(cohort, outcome, selected, pair, split_indices=(train_index, test_index))
        except (ValueError, np.linalg.LinAlgError) as error:
            errors[name] = str(error)
            continue
        models[name] = fitted
        rows.append({"Model": name, "Coefficients": len(fitted["coefficients"]),
                     "Training MSE": fitted["training_mse"], "Test MSPE": fitted["test_mspe"],
                     "Test RMSE": fitted["test_rmse"], "Test R²": fitted["test_r_squared"],
                     "MSPE reduction vs baseline (%)": 100 * (1 - fitted["test_mspe"] / baseline_test["mspe"])
                     if baseline_test["mspe"] > 0 else np.nan})
    return {"comparison": pd.DataFrame(rows), "models": models, "errors": errors,
            "train_indices": train_index, "test_indices": test_index,
            "excluded": int((~complete).sum()), "training_mean": training_mean}


def comparison_summary(result: dict) -> str:
    comparison = result["comparison"]
    fitted = comparison[comparison.Model.ne("Mean baseline")]
    if fitted.empty:
        return "The mean baseline is available, but none of the selected regression models could be fitted; review the messages above."
    sentences = []
    for previous, current in zip(fitted.to_dict("records"), fitted.to_dict("records")[1:]):
        changes = []
        for field in ["Training MSE", "Test MSPE"]:
            before, after = previous[field], current[field]
            direction = "falls" if after < before else "rises" if after > before else "stays"
            label = "training MSE" if field == "Training MSE" else "test MSPE"
            changes.append(f"{label} {direction} from {before:,.4g} to {after:,.4g}")
        sentences.append(f"From {previous['Model']} to {current['Model']}, {' and '.join(changes)}.")
    minimum = comparison["Test MSPE"].min()
    leaders = comparison[np.isclose(comparison["Test MSPE"], minimum, rtol=1e-9, atol=1e-12)].Model.tolist()
    verb = "has" if len(leaders) == 1 else "tie for"
    sentences.append(f"{' and '.join(leaders)} {verb} the lowest observed test MSPE ({minimum:,.4g}) on these {len(result['test_indices']):,} test rows.")
    return " ".join(sentences)


def render_model_comparison(table: pd.DataFrame, source: tuple | None, outcome: str,
                            predictors: list[str], interaction: tuple[str, str] | None, result_panel=None):
    st.subheader("Does a more complex model predict better?")
    st.caption("Compare a simple model, a multiple regression, and an interaction model against a mean-only benchmark.")
    if len(predictors) < 2:
        st.info("Select at least two independent variables above to compare model complexity.")
        return
    token = sha256(repr((source, outcome, predictors)).encode()).hexdigest()[:12]
    left, right = st.columns(2)
    simple_predictor = left.selectbox("Simple model predictor", predictors,
                                     index=predictors.index("tenure") if "tenure" in predictors else 0,
                                     key=f"ols_simple_{token}")
    if interaction is not None:
        pair = interaction
        right.caption("Interaction model adds " + " × ".join(pair) + ", using your selection above.")
    else:
        pair = right.selectbox("Comparison interaction", list(combinations(predictors, 2)),
                               format_func=lambda value: " × ".join(value), key=f"ols_pair_{token}")
    st.caption("Every model uses the same complete customers and the same fixed 80% training / 20% test split (seed 42).")
    settings = (source, outcome, tuple(predictors), simple_predictor, pair)
    if st.button("Compare models", key="ols_compare"):
        st.session_state.pop("ols_comparison", None)
        try:
            result = compare_ols_models(table, outcome, predictors, simple_predictor, pair)
        except (ValueError, np.linalg.LinAlgError) as error:
            st.error(str(error))
        else:
            st.session_state.ols_comparison = (settings, result)
    saved = st.session_state.get("ols_comparison")
    if saved is None or saved[0] != settings:
        return
    result = saved[1]
    publish_linear_comparison(settings, result)
    for name, error in result["errors"].items():
        st.warning(f"{name} model unavailable: {error}")
    comparison = result["comparison"]
    headline, explanation, best = comparison_finding(comparison)
    result_card(result_panel, "linear", headline, explanation,
                metrics=[("Lowest test MSPE", f"{best['Test MSPE']:,.2f}"), ("Test RMSE", f"{best['Test RMSE']:,.2f}"), ("Shared test rows", f"{len(result['test_indices']):,}")] if best is not None else [],
                scope=f"Outcome: {outcome} · same training/test rows across these candidate models",
                caution="This is one fixed test split, not a guarantee of future performance. No model is automatically selected.")
    with result_panel if result_panel is not None else st.container():
        st.markdown("**Compare prediction error · lower is better**")
        st.altair_chart(labeled_bars(comparison, "Model", "Test MSPE", title="Test MSPE (squared outcome units)", number_format=",.2f", lower_is_better=True), width="stretch")
    st.caption(f"Shared training rows: {len(result['train_indices']):,} · Shared test rows: {len(result['test_indices']):,} · Rows excluded across all selected variables: {result['excluded']:,}")
    st.caption(f"Simple: {simple_predictor} · Multiple: {', '.join(predictors)} · Interaction adds: {' × '.join(pair)}")
    st.dataframe(comparison, hide_index=True, width="stretch", column_config={
        "Coefficients": st.column_config.NumberColumn("Coefficients¹", format="%d"),
        **{field: st.column_config.NumberColumn(format="%.4g") for field in
           ["Training MSE", "Test MSPE", "Test RMSE", "Test R²"]},
        "MSPE reduction vs baseline (%)": st.column_config.NumberColumn(format="%+.2f%%"),
    })
    st.caption("¹ Includes the intercept, categorical dummy coefficients, and interaction coefficients. Lower errors are better; RMSE uses the outcome's original units. Blank metrics mean N/A.")
    st.subheader("Training vs testing · did complexity help?")
    st.write("Training MSE measures error on rows used to fit the model. Test MSPE measures prediction error on unseen rows; use it to compare these models. Both average squared errors, so lower is better.")
    st.altair_chart(training_test_chart(comparison), width="stretch")
    st.caption(f"Outcome: {outcome} · same {len(result['train_indices']):,} training and {len(result['test_indices']):,} test rows in every model · errors in squared outcome units. Coefficient counts include the intercept.")
    st.info("What the results show: " + comparison_summary(result))
    st.caption("Look for falling test error as complexity increases. Training error falling while test error rises is a possible sign of overfitting; a small rise on one split is not proof. There is no universal acceptable training–test gap.")
    st.caption("Calculated locally. This fixed test split supports exploration; the lowest observed error does not guarantee the best future model and no model is automatically selected.")
    unknown = {name: model["unknown_categories"] for name, model in result["models"].items() if model["unknown_categories"]}
    if unknown:
        st.warning("Test category values absent from training use reference encoding: " + ", ".join(f"{name}: {count:,}" for name, count in unknown.items()) + ".")
    with st.expander("Benchmark details"):
        baseline = comparison.iloc[0]
        st.write(f"For {outcome}, the mean-only benchmark predicts the training mean ({result['training_mean']:,.4g}) for every test row. Its test MSPE is {baseline['Test MSPE']:,.4g} on {len(result['test_indices']):,} held-out rows.")
    return result


def render_linear_regression(table: pd.DataFrame | None, source: tuple | None, result_panel=None) -> None:
    if result_panel is None:
        st.subheader("Linear Regression")
    render_theory("linear")
    if table is None:
        empty_result(result_panel, "Upload data, choose a numeric outcome, and fit a model to see its prediction error.")
        st.info("Upload a CSV or Excel file in the sidebar to get started.")
        return
    outcomes = [column for column in table if numeric_values(table[column]) is not None]
    if not outcomes:
        st.info("The dataset needs a numeric dependent variable to fit an OLS model.")
        return
    outcome = st.selectbox(
        "Dependent variable", outcomes,
        index=outcomes.index("MonthlyCharges") if "MonthlyCharges" in outcomes else 0,
        key="linear_outcome",
    )
    options = predictor_columns(table, outcome)
    defaults = [column for column in ("tenure", "Contract", "InternetService") if column in options]
    predictors = st.multiselect(
        "Independent variables", options, default=defaults, key="linear_predictors",
        help="Choose variables available when predicting the outcome. Exclude customer IDs.",
    )
    interaction = None
    if len(predictors) > 1 and st.checkbox("Include an interaction", key="linear_interaction"):
        pairs = list(combinations(predictors, 2))
        interaction = st.selectbox("Interaction variables", pairs, format_func=lambda pair: " × ".join(pair))
    st.caption("OLS fits 80% of complete rows and evaluates predictions on the remaining 20%. Numeric values use their original units.")
    settings = (source, outcome, tuple(predictors), interaction)
    if st.button("Fit OLS model", type="primary", disabled=not predictors):
        st.session_state.pop("linear_fit", None)
        try:
            result = fit_ols(table, outcome, predictors, interaction, test_fraction=0.2)
        except (ValueError, np.linalg.LinAlgError) as error:
            st.error(str(error))
            return
        st.session_state.linear_fit = (settings, result)

    comparison_result = render_model_comparison(table, source, outcome, predictors, interaction, result_panel)

    saved = st.session_state.get("linear_fit")
    current_fit = saved[1] if saved is not None and saved[0] == settings else None
    residual_fit = current_fit
    residual_scope = "Current OLS model"
    if residual_fit is None and comparison_result is not None:
        residual_fit = comparison_result["models"].get("Multiple")
        residual_scope = "Multiple regression from the model comparison"
    if residual_fit is not None:
        st.caption(f"{residual_scope} · Outcome: {outcome} · training residuals, not held-out prediction errors.")
        render_ols_plots(residual_fit["points"])
        diagnostics = residual_fit["diagnostics"]
        if not diagnostics.empty:
            variance = diagnostics.iloc[0]
            message = f"Variance check (Breusch–Pagan): {variance['Interpretation']} (p = {variance['p-value']:.3g})."
            if variance["p-value"] < .05:
                st.warning(message + " The constant-spread assumption is questionable; do not assume an ideal random cloud. Inspect the plot for curves and clusters too.")
            else:
                st.caption(message + " This does not establish random residuals; inspect the plot for curves, clusters, and changing spread too.")
    if current_fit is None:
        if comparison_result is None:
            empty_result(result_panel, "Choose your predictors, then click Fit OLS model or Compare models. The current result will appear here.")
        return
    result = current_fit
    publish_linear(settings, result)
    if comparison_result is None:
        result_card(result_panel, "linear", f"Test RMSE is {result['test_rmse']:,.2f} for {outcome}",
                    "This is the root mean squared prediction error on rows not used to fit this model. Compare models to check whether extra complexity helps.",
                    metrics=[("Test RMSE", f"{result['test_rmse']:,.2f}"), ("Training R²", f"{result['r_squared']:.1%}"), ("Test rows", f"{result['test_rows']:,}")],
                    scope=f"Outcome: {outcome} · {result['rows']:,} training rows · {result['test_rows']:,} held-out rows",
                    caution="Training fit and held-out prediction error answer different questions. Coefficients describe associations, not causal effects.")
    with st.expander("OLS statistics, coefficients & diagnostics"):
        metrics = st.columns(4)
        metrics[0].metric("R-squared", f"{result['r_squared']:.4f}")
        metrics[1].metric("Adjusted R-squared", f"{result['adjusted_r_squared']:.4f}")
        metrics[2].metric("F-statistic", f"{result['f_statistic']:.4g}")
        f_pvalue = "<0.001" if result["f_pvalue"] < 0.001 else f"{result['f_pvalue']:.3g}"
        metrics[3].metric("F-test p-value", f_pvalue)
        more = st.columns(4)
        more[0].metric("SSE (training)", f"{result['sse']:,.3g}")
        more[1].metric("SST (training)", f"{result['sst']:,.3g}")
        more[2].metric("Training MSE", f"{result['training_mse']:,.4g}")
        more[3].metric("Test MSPE", f"{result['test_mspe']:,.4g}")
        st.caption(
            f"Training rows {result['rows']:,} · Test rows {result['test_rows']:,} · Excluded {result['excluded']:,} · "
            f"Coefficients including intercept {len(result['coefficients'])} · Model df {result['model_df']} · Residual df {result['residual_df']}"
        )
        st.caption(
            "R-squared measures the variation explained in these fitted rows. The F-test checks "
            "whether all slope coefficients are zero together."
        )
        coefficients = result["coefficients"]
        equation = [f"Predicted {outcome} = {coefficients.iloc[0]['Coefficient']:.6g}"]
        for row in coefficients.iloc[1:].itertuples(index=False, name=None):
            term, _, weight = row[:3]
            sign = "+" if weight >= 0 else "-"
            equation.append(f"    {sign} {abs(weight):.6g} × {term}")
        st.markdown("**Fitted equation and coefficient tests**")
        with st.expander("How it works · fitted OLS equation"):
            st.code("\n".join(equation), language=None)
        if result["unknown_categories"]:
            st.warning(f"{result['unknown_categories']} test values have categories absent from training and use the reference encoding.")
        if result["references"]:
            st.text("Reference categories are " + ", ".join(result["references"]) + ".")
            st.caption("Category terms equal 1 for that category and 0 otherwise.")
        st.dataframe(
            coefficients, hide_index=True, width="stretch",
            column_config={
                column: st.column_config.NumberColumn(format="%.5g")
                for column in coefficients.columns[2:]
            },
        )
        st.caption(
            "Each t-test checks whether one coefficient is zero, holding the other variables fixed. "
            "The table includes standard errors and 95% confidence intervals."
        )
        if result["simple"] is not None:
            st.markdown("**Simple regression fitted line**")
            simple = result["simple"].sample(min(len(result["simple"]), 2000), random_state=42)
            points = alt.Chart(simple).mark_circle(opacity=0.4, color="#603f8d").encode(x="X:Q", y="Actual:Q")
            line = alt.Chart(result["simple"].sort_values("X")).mark_line(color="#bd4a76").encode(x="X:Q", y="Fitted:Q")
            st.altair_chart(points + line, width="stretch")
        st.markdown("**Residual tests**")
        if result["diagnostics"].empty:
            st.info("Residual tests are unavailable because the fit has essentially zero residual variation.")
        else:
            st.dataframe(
                result["diagnostics"], hide_index=True, width="stretch",
                column_config={
                    "Statistic": st.column_config.NumberColumn(format="%.4g"),
                    "p-value": st.column_config.NumberColumn(format="%.3g"),
                },
            )
        st.markdown("**Model Summary**")
        st.write(
            f"The model uses {len(coefficients)} coefficients to fit {result['rows']:,} training rows. "
            f"It explains {result['r_squared']:.1%} of training variation. Training MSE is {result['training_mse']:.4g} "
            f"and test MSPE is {result['test_mspe']:.4g} on {result['test_rows']:,} separate rows."
        )
        st.caption(
            "Interpretations use a 0.05 threshold. Classical OLS tests assume a linear model, "
            "independent errors, and constant error variance. Normal errors support exact small-sample tests."
        )


def render_ols_plots(points: pd.DataFrame) -> None:
    plotted = points.sample(min(len(points), 2000), random_state=42)
    st.subheader("Residuals vs fitted")
    st.write("A residual is actual minus fitted. Look for a random cloud around zero with a similar vertical spread across fitted values. Curves suggest a missing pattern; a funnel suggests changing error variance. The data may not meet this ideal.")
    residuals = alt.Chart(plotted).mark_circle(size=35, opacity=0.45, color="#603F8D").encode(
        x=alt.X("Fitted:Q", title="Fitted value"),
        y=alt.Y("Residual:Q", title="Residual (actual − fitted)"),
        tooltip=["Actual:Q", "Fitted:Q", "Residual:Q"],
    )
    zero = alt.Chart(pd.DataFrame({"Zero": [0]})).mark_rule(
        color="#8B7A9F", strokeDash=[5, 4]
    ).encode(y="Zero:Q")
    st.altair_chart((residuals + zero).properties(height=340), width="stretch")
    st.caption(
        f"Showing a fixed sample of {len(plotted):,} of {len(points):,} fitted rows. The dashed line is zero error. Positive residuals mean underprediction; negative residuals mean overprediction."
    )


def training_test_chart(comparison: pd.DataFrame):
    data = comparison.copy()
    data["Complexity"] = data["Model"] + " · " + data["Coefficients"].astype(str)
    data["Model order"] = np.arange(len(data))
    base = alt.Chart(data).transform_fold(["Training MSE", "Test MSPE"], as_=["Error", "Value"]).encode(
        x=alt.X("Complexity:N", sort=data["Complexity"].tolist(), title="Model · coefficient count", axis=alt.Axis(labelAngle=0, labelLimit=145)),
        y=alt.Y("Value:Q", title="Mean squared error · lower is better", scale=alt.Scale(zero=True, padding=35)),
        color=alt.Color("Error:N", scale=alt.Scale(domain=["Training MSE", "Test MSPE"], range=["#603F8D", "#BD4A76"]), legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Model:N", alt.Tooltip("Coefficients:Q", format="d"), "Error:N", alt.Tooltip("Value:Q", format=",.2f")],
    )
    lines = base.mark_line(point=True, strokeWidth=2.5).encode(order="Model order:Q", strokeDash=alt.StrokeDash("Error:N", scale=alt.Scale(domain=["Training MSE", "Test MSPE"], range=[[1, 0], [6, 3]]), legend=None))
    training_labels = base.transform_filter(alt.datum.Error == "Training MSE").mark_text(dy=-13, fontSize=11).encode(text=alt.Text("Value:Q", format=",.2f"))
    test_labels = base.transform_filter(alt.datum.Error == "Test MSPE").mark_text(dy=15, fontSize=11, fontWeight="bold").encode(text=alt.Text("Value:Q", format=",.2f"))
    return (lines + training_labels + test_labels).properties(height=330)
