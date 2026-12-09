from hashlib import sha256
from math import isclose

import altair as alt
import pandas as pd
import streamlit as st
from theory import render_theory
from ai_context import publish_churn
from scipy.stats import chi2_contingency

from data import clean_labels, numeric_values
from overview import render_relationships
from results_view import result_card, empty_result, churn_finding


def normalized_name(value: str) -> str:
    return "".join(character for character in str(value).casefold() if character.isalnum())


def outcome_options(table: pd.DataFrame) -> dict[str, list[str]]:
    """Recognize binary fields; preserve Yes/No semantics for named Churn fields."""
    options = {}
    for column in table:
        values = clean_labels(table[column]).str.casefold()
        observed = set(values.dropna().unique())
        if normalized_name(column) == "churn" and observed & {"yes", "no"}:
            options[column] = ["no", "yes"]
        elif len(observed) == 2:
            options[column] = sorted(observed)
    return dict(sorted(options.items(), key=lambda item: normalized_name(item[0]) != "churn"))


def grouping_fields(table: pd.DataFrame, outcome: str) -> dict[str, pd.Series]:
    fields = {}
    preferred = ("contract", "internetservice", "paymentmethod", "tenuregroup")
    columns = sorted(table.columns, key=lambda column: preferred.index(normalized_name(column))
                     if normalized_name(column) in preferred else len(preferred))
    for column in columns:
        if column == outcome or normalized_name(column).endswith("id"):
            continue
        values = clean_labels(table[column])
        levels = values.nunique()
        if normalized_name(column) in preferred or 1 < levels <= 30:
            fields[column] = values
    tenure_column = next((column for column in table if normalized_name(column) == "tenure"), None)
    if tenure_column is not None and tenure_column != outcome:
        tenure = numeric_values(table[tenure_column])
        if tenure is None:
            tenure = pd.to_numeric(clean_labels(table[tenure_column]), errors="coerce").astype(float)
            tenure = tenure.replace([float("inf"), -float("inf")], float("nan"))
        if tenure is not None and not any(normalized_name(field) == "tenuregroup" for field in fields):
            fields["Tenure Group"] = pd.cut(
                tenure.where(tenure.ge(0) & tenure.mod(1).eq(0)),
                bins=[-1, 12, 24, float("inf")],
                labels=["0–12 months", "13–24 months", "25+ months"],
            ).astype("string")
    return dict(sorted(fields.items(), key=lambda item: preferred.index(normalized_name(item[0]))
                       if normalized_name(item[0]) in preferred else len(preferred)))


def display_name(column: str) -> str:
    return {"internetservice": "Internet Service", "paymentmethod": "Payment Method",
            "tenuregroup": "Tenure Group"}.get(normalized_name(column), column)


def calculate_concentration(
    table: pd.DataFrame, outcome: str, positive: str, valid_labels: list[str],
    group_labels: pd.Series, filter_labels: pd.Series | None = None,
    filter_value: str | None = None,
) -> dict:
    """One filtered cohort supplies every metric, display, and relationship test."""
    labels = clean_labels(table[outcome]).str.casefold()
    group_labels = clean_labels(group_labels)
    mask = pd.Series(True, index=table.index)
    if filter_labels is not None and filter_value is not None:
        mask = clean_labels(filter_labels).eq(filter_value).fillna(False)
    labels, group_labels = labels[mask], group_labels[mask]
    valid = labels.isin(valid_labels)
    churned = labels.eq(positive).fillna(False) & valid
    total, valid_count, churn_count = len(labels), int(valid.sum()), int(churned.sum())
    overall = churn_count / valid_count if valid_count else float("nan")
    missing_group = "(Missing)"
    while group_labels.eq(missing_group).any():
        missing_group = f"({missing_group})"
    groups = pd.DataFrame({"Group": group_labels.fillna(missing_group),
                           "churned": churned, "valid": valid}).groupby("Group", as_index=False).agg(
        total_customers=("churned", "size"), churned_customers=("churned", "sum"),
        valid_labels=("valid", "sum"),
    )
    groups["churn_rate"] = groups.churned_customers.div(groups.valid_labels.where(groups.valid_labels.ne(0))).astype(float)
    groups["difference_pp"] = 100 * (groups.churn_rate - overall)
    test_rows = valid & group_labels.notna()
    observed = pd.crosstab(group_labels[test_rows], labels[test_rows])
    test = chi2_contingency(observed, correction=False) if min(observed.shape) >= 2 else None
    return {"groups": groups, "total": total, "valid_count": valid_count,
            "churn_count": churn_count, "overall_rate": overall,
            "observed": observed, "test": test, "filtered_table": table.loc[mask]}


def ordered_groups(result: dict, measure: str) -> pd.DataFrame:
    field = "churn_rate" if measure == "Churn Rate (%)" else "churned_customers"
    return result["groups"].sort_values([field, "Group"], ascending=[False, True], na_position="last")


def concentration_summary(result: dict) -> str:
    groups = result["groups"]
    usable = groups.dropna(subset=["churn_rate"])
    if usable.empty:
        return "No valid churn outcomes are available in the current selection."
    highest = usable.churn_rate.max()
    rate_leaders = usable[usable.churn_rate.map(lambda value: isclose(value, highest, rel_tol=0, abs_tol=1e-12))]
    count_leaders = usable[usable.churned_customers.eq(usable.churned_customers.max())]

    def descriptions(rows):
        return "; ".join(f"{row.Group} ({int(row.total_customers):,} customers, "
                         f"{int(row.churned_customers):,} churned, {row.churn_rate:.2%} churn)"
                         for row in rows.sort_values("Group").itertuples())

    if set(rate_leaders.Group) == set(count_leaders.Group):
        verb = "leads" if len(rate_leaders) == 1 else "tie for the lead"
        return f"{descriptions(rate_leaders)} {verb} in both churn rate and number of customers who churned."
    rate_verb = "has" if len(rate_leaders) == 1 else "tie for"
    count_verb = "has" if len(count_leaders) == 1 else "tie for"
    overlap = set(rate_leaders.Group) & set(count_leaders.Group)
    shared = f" ({', '.join(sorted(overlap))} also leads both measures)" if overlap else ""
    return (f"{descriptions(rate_leaders)} {rate_verb} the highest churn rate, while "
            f"{descriptions(count_leaders)} {count_verb} the most customers who churned{shared}.")


def concentration_chart(result: dict, measure: str, group_title: str):
    groups = ordered_groups(result, measure)
    rate_view = measure == "Churn Rate (%)"
    field = "churn_rate" if rate_view else "churned_customers"
    maximum = groups[field].max()
    maximum = float(maximum) if pd.notna(maximum) else -1
    base = alt.Chart(groups).encode(
        y=alt.Y("Group:N", sort=groups.Group.tolist(), title=None, axis=alt.Axis(labelLimit=210)),
        x=(alt.X("churn_rate:Q", title="Churn Rate (%)", axis=alt.Axis(format=".0%", values=[0, .25, .5, .75, 1]),
                 scale=alt.Scale(domain=[0, 1])) if rate_view else
           alt.X("churned_customers:Q", title="Customers Who Churned", axis=alt.Axis(format=",d", tickMinStep=1))),
        tooltip=[alt.Tooltip("Group:N", title=group_title),
                 alt.Tooltip("total_customers:Q", title="Total customers", format=",d"),
                 alt.Tooltip("churned_customers:Q", title="Customers who churned", format=",d"),
                 alt.Tooltip("valid_labels:Q", title="Valid churn labels", format=",d"),
                 alt.Tooltip("churn_rate:Q", title="Churn rate", format=".2%")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.condition(alt.datum[field] == maximum, alt.value("#79519d"), alt.value("#d8c9e6")))
    threshold = .55 if rate_view else maximum * .55
    inside = f"datum['{field}'] > {threshold}"
    labels = base.mark_text(fontSize=12,
        dx=alt.ExprRef(expr=f"{inside} ? -6 : 6"),
        align=alt.ExprRef(expr=f"{inside} ? 'right' : 'left'")).encode(
        text=alt.Text(f"{field}:Q", format=".2%" if rate_view else ",d"),
        color=alt.condition((alt.datum[field] > threshold) & (alt.datum[field] == maximum), alt.value("white"), alt.value("#493454")))
    if rate_view and pd.notna(result["overall_rate"]):
        reference = alt.Chart(pd.DataFrame({"overall_rate": [result["overall_rate"]]})).mark_rule(
            color="#332044", strokeDash=[5, 4], size=2,
        ).encode(x="overall_rate:Q", tooltip=[alt.Tooltip("overall_rate:Q", title="Filtered overall churn rate", format=".2%")])
        bars = bars + reference
    return (bars + labels).properties(height=alt.Step(38))


def render_churn_explorer(table: pd.DataFrame | None, result_panel=None) -> None:
    if result_panel is None:
        st.subheader("Customer Churn Explorer")
    render_theory("churn")
    if table is None:
        empty_result(result_panel, "Upload customer data, then choose an outcome and grouping to see the leading churn group.")
        st.info("Upload a CSV or Excel file in the sidebar to explore churn.")
        return
    if table.empty:
        st.info("The file contains no customer rows to compare.")
        return
    outcomes = outcome_options(table)
    if not outcomes:
        empty_result(result_panel, "A binary outcome is needed before churn rates can be shown.")
        st.warning("Choose a file with a binary churn outcome, such as Churn with Yes/No labels, or a field with two distinct nonmissing values.")
        return

    token = sha256(repr(st.session_state.get("source", tuple(table.columns))).encode()).hexdigest()[:12]
    outcome = st.selectbox("Churn outcome", list(outcomes), key=f"churn_outcome_{token}")
    labels = outcomes[outcome]
    positive_default = next((value for value in ("yes", "true", "1", "1.0") if value in labels), labels[-1])
    positive = st.selectbox("Value meaning churn", labels, index=labels.index(positive_default),
                            format_func=lambda value: {"yes": "Yes", "no": "No", "true": "True", "false": "False"}.get(value, value),
                            key=f"churn_positive_{token}_{outcome}")
    st.caption(f"Churn means {positive!r}; valid outcome labels are {', '.join(labels)}. Outcome labels ignore case and surrounding whitespace.")
    fields = grouping_fields(table, outcome)
    if not fields:
        st.info("Add a categorical field with 2–30 distinct values to compare churn groups.")
        return

    st.subheader("Where is churn concentrated?")
    group_by = st.selectbox("Group by", list(fields), format_func=display_name,
                            key=f"churn_group_{token}_{outcome}")
    telco = normalized_name(outcome) == "churn" and any(normalized_name(field) == "contract" for field in fields)
    filters = [field for field in fields if field != group_by and
               (not telco or normalized_name(field) in {"internetservice", "tenuregroup"})]
    filter_by = st.selectbox("Filter by", [None, *filters],
                             format_func=lambda value: "All customers" if value is None else display_name(value),
                             key=f"churn_filter_{token}_{outcome}_{group_by}")
    filter_value = None
    if filter_by is not None:
        filter_values = sorted(fields[filter_by].dropna().unique())
        if not filter_values:
            st.info("This filter field has no usable values. Choose All customers or another field.")
            return
        filter_value = st.selectbox("Filter value", filter_values,
                                    key=f"churn_filter_value_{token}_{outcome}_{filter_by}")
    if any(normalized_name(field) == "tenuregroup" for field in fields) and not any(normalized_name(column) == "tenuregroup" for column in table):
        st.caption("Tenure Group: 0–12, 13–24, and 25+ months; missing, negative, or nonwhole tenure values form a separate group.")

    result = calculate_concentration(table, outcome, positive, labels, fields[group_by],
                                     fields[filter_by] if filter_by is not None else None, filter_value)
    publish_churn(result, outcome, positive, labels, group_by, filter_by, filter_value)
    headline, explanation = churn_finding(result)
    result_card(result_panel, "churn", headline, explanation,
                scope=f"Grouped by {display_name(group_by)} · {display_name(filter_by) + ' = ' + str(filter_value) if filter_by else 'All customers'} · {outcome} = {positive}",
                caution="Describes an association, not a cause. Small-group rates can be unstable.")
    with result_panel if result_panel is not None else st.container():
        customers, lost, rate = st.columns(3)
        customers.metric("Total customers", f"{result['total']:,}")
        lost.metric("Customers who left", f"{result['churn_count']:,}")
        rate.metric("Overall churn rate", f"{result['overall_rate']:.2%}" if result["valid_count"] else "N/A")
    st.caption("All results below use the current filters. Group sizes count every row; churn rates use valid binary outcomes only.")
    excluded = result["total"] - result["valid_count"]
    if excluded:
        st.caption(f"{excluded:,} rows with missing or invalid outcomes are excluded from rates and the relationship test.")
    if not result["total"]:
        st.info("No customers match the current filter. Choose another value or All customers.")
        return
    with result_panel if result_panel is not None else st.container():
        measure = st.radio("Show", ["Churn Rate (%)", "Customers Who Churned (count)"], horizontal=True,
                           key=f"churn_measure_{token}")
        st.altair_chart(concentration_chart(result, measure, display_name(group_by)), width="stretch")
        if measure == "Churn Rate (%)" and result["valid_count"]:
            st.caption(f"Dashed line: filtered overall churn rate {result['overall_rate']:.2%}. Darker bars lead the selected measure.")
    if not result["valid_count"]:
        st.info("No valid churn outcomes are available in the current selection; churn rates are unavailable.")
    groups = ordered_groups(result, measure)
    st.dataframe(groups, column_order=["Group", "total_customers", "churned_customers", "churn_rate", "difference_pp"],
                 hide_index=True, width="stretch", column_config={
                     "Group": display_name(group_by), "total_customers": "Group size",
                     "churned_customers": "Customers who churned",
                     "churn_rate": st.column_config.NumberColumn("Churn rate", format="percent"),
                     "difference_pp": st.column_config.NumberColumn("Difference vs overall (pp)", format="%+.2f pp"),
                 })
    st.markdown("**Model Summary**")
    st.write(concentration_summary(result))
    with st.expander("Test the relationship"):
        st.write(f"Does {display_name(group_by)} have an association with {outcome} in the current selection?")
        st.caption("The chi-square test measures evidence of an association; it does not establish causation. Missing groups and invalid outcomes are excluded from this test.")
        st.markdown("**Observed counts**")
        st.dataframe(result["observed"], width="stretch")
        test = result["test"]
        if test is not None:
            st.markdown("**Expected counts under independence**")
            st.dataframe(pd.DataFrame(test.expected_freq, index=result["observed"].index,
                                      columns=result["observed"].columns), width="stretch")
            st.write(f"Chi-square {test.statistic:.3f} · df {test.dof} · p-value {test.pvalue:.3g}")
            st.write("There is evidence of an association at the 5% significance level." if test.pvalue < .05 else
                     "There is insufficient evidence of an association at the 5% significance level.")
            if (test.expected_freq < 5).any():
                st.warning("Some expected counts are below five. The chi-square approximation can be unreliable.")
        else:
            st.info("Two observed groups and both churn labels are needed for the test.")
    render_relationships(result["filtered_table"], "churn")
