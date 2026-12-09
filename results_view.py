"""Local, calculation-backed takeaways. These views never call an AI service."""

from html import escape
import math

import altair as alt
import pandas as pd
import streamlit as st


def begin_result_views():
    st.session_state.result_takeaways = {}


def result_card(panel, kind, headline, explanation, *, metrics=(), scope="", caution=""):
    summary = {"headline": headline, "explanation": explanation, "scope": scope, "caution": caution}
    st.session_state.setdefault("result_takeaways", {})[kind] = summary
    cells = ''.join(f'<div class="result-number"><span>{escape(str(label))}</span><strong>{escape(str(value))}</strong></div>' for label, value in metrics)
    with panel if panel is not None else st.container():
        st.html(f'''<section class="result-card" aria-label="Current calculated result">
            <div class="result-eyebrow">RESULT AT A GLANCE <span>CALCULATED LOCALLY</span></div>
            <h3>{escape(headline)}</h3><p>{escape(explanation)}</p>
            {f'<div class="result-numbers">{cells}</div>' if cells else ''}
            {f'<div class="result-scope">{escape(scope)}</div>' if scope else ''}
            {f'<div class="result-caution">{escape(caution)}</div>' if caution else ''}
        </section>''')


def empty_result(panel, instruction):
    if panel is not None:
        with panel:
            st.html(f'<div class="result-empty"><strong>Your result will appear here</strong><p>{escape(instruction)}</p></div>')


def quality_finding(summary, rows, duplicates):
    missing = summary["Missing count"].sum()
    affected = summary.loc[summary["Missing count"].gt(0)]
    if rows == 0:
        return "No data rows to analyse", "Upload a nonempty file before drawing a conclusion."
    if missing:
        leader = affected.sort_values("Missing count", ascending=False).iloc[0]
        return (f"Review {int(missing):,} blank cells before modelling",
                f"{len(affected):,} of {len(summary):,} columns contain blanks. {leader['Column']} has the most ({int(leader['Missing count']):,}). Repeated rows beyond the first: {duplicates:,}.")
    if duplicates:
        return f"Review {duplicates:,} repeated rows", "No null or whitespace-only cells were found. A repeated row is not automatically an error."
    return "No blanks or repeated rows found", "These checks found no nulls, whitespace-only cells, or repeated rows beyond the first occurrence."


def churn_finding(result):
    groups = result["groups"].dropna(subset=["churn_rate"])
    if groups.empty:
        return "No churn rate is available", "The current selection has no valid binary outcome labels."
    highest = groups[groups.churn_rate.eq(groups.churn_rate.max())]
    leader = highest.sort_values("Group").iloc[0]
    title = f"Churn is highest in {leader['Group']}" if len(highest) == 1 else f"{len(highest)} groups tie for the highest churn rate"
    difference = 100 * (leader.churn_rate - result["overall_rate"])
    relation = f"{abs(difference):.2f} percentage points {'above' if difference >= 0 else 'below'} the filtered overall rate"
    body = f"{int(leader.churned_customers):,} of {int(leader.valid_labels):,} valid outcomes are churn ({leader.churn_rate:.2%}); group size {int(leader.total_customers):,}. That is {relation}."
    most = groups[groups.churned_customers.eq(groups.churned_customers.max())]
    if len(most) == 1:
        count_leader = most.iloc[0]
        share = count_leader.churned_customers / result["churn_count"] if result["churn_count"] else 0
        body += f" {count_leader.Group} also contributes the most departures ({int(count_leader.churned_customers):,}; {share:.1%} of observed churn)." if len(highest) == 1 and count_leader.Group == leader.Group else f" Most departures come from {count_leader.Group} ({int(count_leader.churned_customers):,}; group size {int(count_leader.total_customers):,})."
    return title, body


def comparison_finding(comparison):
    usable = comparison.loc[comparison["Test MSPE"].map(lambda value: pd.notna(value) and math.isfinite(value))]
    if usable.empty:
        return "Test error is unavailable", "There are no finite test MSPE values to compare.", None
    best_rows = usable.loc[usable["Test MSPE"].eq(usable["Test MSPE"].min())]
    best = best_rows.iloc[0]
    title = f"{best['Model']} has the lowest observed test error" if len(best_rows) == 1 else f"{len(best_rows)} models tie for the lowest test error"
    body = f"Test MSPE {best['Test MSPE']:,.2f}; test RMSE {best['Test RMSE']:,.2f} in outcome units. Lower test error is better."
    indexed = comparison.set_index("Model")
    if {"Multiple", "Interaction"}.issubset(indexed.index):
        multiple, interaction = indexed.loc["Multiple", "Test MSPE"], indexed.loc["Interaction", "Test MSPE"]
        if pd.notna(multiple) and pd.notna(interaction):
            if math.isclose(multiple, interaction, rel_tol=0, abs_tol=1e-12):
                body += " Adding the interaction did not change test MSPE."
            else:
                body += f" Adding the interaction {'reduced' if interaction < multiple else 'increased'} test MSPE from {multiple:,.2f} to {interaction:,.2f}."
    return title, body, best


def confusion_finding(metrics):
    positives = metrics["TP"] + metrics["FN"]
    flagged = metrics["TP"] + metrics["FP"]
    if not positives:
        return "No actual positives in this test set", "Recall cannot be evaluated without actual positive cases."
    body = f"Recall: {metrics['TP']:,} of {positives:,} actual positives were caught ({metrics['Recall / TPR']:.1%}). "
    body += f"Precision: {metrics['TP']:,} of {flagged:,} flagged rows were actual positives ({metrics['Precision']:.1%})." if flagged else "No rows were flagged, so precision is unavailable."
    return f"Caught {metrics['TP']:,} positives; missed {metrics['FN']:,}", body


def labeled_bars(frame, label, value, *, title, number_format=",d", lower_is_better=False):
    data = frame.copy()
    data[label] = data[label].astype(str)
    finite = data[value].dropna()
    highlight = (finite.min() if lower_is_better else finite.max()) if len(finite) else 0
    top = float(finite.max()) if len(finite) else 0
    base = alt.Chart(data).encode(
        y=alt.Y(f"{label}:N", sort=alt.SortField(field=value, order="ascending" if lower_is_better else "descending"), title=None,
                  axis=alt.Axis(labelLimit=190)),
        x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=[0, top * 1.22 if top > 0 else 1])),
        tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=number_format)],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.condition(alt.datum[value] == highlight, alt.value("#79519d"), alt.value("#d8c9e6")))
    inside = f"datum['{value}'] > {top * .55}"
    labels = base.mark_text(align=alt.ExprRef(expr=f"{inside} ? 'right' : 'left'"),
        dx=alt.ExprRef(expr=f"{inside} ? -7 : 7"), fontSize=12).encode(
            text=alt.Text(f"{value}:Q", format=number_format),
            color=alt.condition((alt.datum[value] > top * .55) & (alt.datum[value] == highlight), alt.value("white"), alt.value("#493454")))
    return (bars + labels).properties(height=alt.Step(34))


def render_overall_findings():
    summaries = st.session_state.get("result_takeaways", {})
    if not summaries:
        st.info("Upload a dataset and run an analysis to see its conclusions here.")
        return
    st.subheader("What your current results show")
    cards = []
    labels = {"overview": "Data quality", "churn": "Churn", "linear": "Linear regression", "logistic": "Logistic regression", "confusion": "Prediction errors", "segments": "Segments", "sentiment": "Separate text analysis"}
    for kind, item in summaries.items():
        cards.append(f'<div class="finding-tile"><span>{labels.get(kind, kind)}</span><strong>{escape(item["headline"])}</strong><p>{escape(item["explanation"])}</p><small>{escape(item["scope"])}</small></div>')
    st.html('<div class="finding-grid">' + ''.join(cards) + '</div>')
    st.caption("Calculated locally from current settings. Each analysis keeps its own outcome, filters, and evaluation rows. These are findings to interpret, not evidence that an intervention will work.")
