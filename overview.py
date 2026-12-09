import altair as alt
import pandas as pd
import streamlit as st
from theory import render_theory
from ai_context import publish, safe_columns
from pandas.api.types import is_string_dtype
from data import numeric_values, clean_labels
from results_view import result_card, empty_result, quality_finding, labeled_bars


def missing_cells(values: pd.Series) -> pd.Series:
    missing = values.isna()
    if is_string_dtype(values.dtype):
        blank = values.astype("string").str.strip().eq("").fillna(False)
        missing = missing | blank
    return missing


def render_data_overview(table: pd.DataFrame | None, result_panel=None) -> None:
    if result_panel is None:
        st.subheader("Data Overview")
    render_theory("overview")
    if table is None:
        empty_result(result_panel, "Upload a CSV or Excel file to see the first data-quality finding.")
        st.info("Upload a CSV or Excel file in the sidebar, or select the sample data.")
        return

    with st.expander("Data preview"):
        st.caption(f"Showing {min(len(table), 100):,} of {len(table):,} rows")
        st.dataframe(table.head(100), hide_index=True, width="stretch", height=415)

    row_count = len(table)
    duplicate_count = int(table.duplicated().sum())

    column_summary = pd.DataFrame({
        "Column": table.columns.map(str),
        "Inferred type": table.dtypes.map(str).to_numpy(),
        "Missing count": [int(missing_cells(values).sum()) for _, values in table.items()],
    })
    column_summary["Missing percentage"] = (
        column_summary["Missing count"].div(row_count) if row_count else float("nan")
    )
    headline, explanation = quality_finding(column_summary, row_count, duplicate_count)
    result_card(result_panel, "overview", headline, explanation,
                scope=f"{row_count:,} rows · {len(table.columns):,} columns · full dataset",
                caution="Missing values are not automatically zero. These checks do not establish that values, units, or coverage are correct.")
    with result_panel if result_panel is not None else st.container():
        rows, columns, duplicates = st.columns(3)
        rows.metric("Rows", f"{row_count:,}")
        columns.metric("Columns", f"{len(table.columns):,}")
        duplicates.metric("Duplicate rows", f"{duplicate_count:,}")
        missing = column_summary.loc[column_summary["Missing count"].gt(0)].sort_values("Missing count", ascending=False)
        if not missing.empty:
            st.markdown("**Where are the missing values?**")
            st.altair_chart(labeled_bars(missing.head(8), "Column", "Missing count", title="Missing cells"), width="stretch")
            if len(missing) > 8:
                st.caption("Showing the eight columns with the most missing cells; all columns are in the detail table.")
    with st.expander("Column details & missing values"):
        st.dataframe(column_summary, hide_index=True, width="stretch",
                     column_config={"Missing percentage": st.column_config.NumberColumn(format="percent")})
    st.caption("Missing counts include nulls and whitespace-only cells. Duplicate counts exclude the first occurrence.")
    allowed = safe_columns(table.columns)
    quality = column_summary[column_summary.Column.isin(allowed)].head(60)
    publish("overview", allowed, {"row_count": row_count, "column_count": len(table.columns),
            "duplicate_rows_beyond_first": duplicate_count,
            "columns": quality.to_dict("records"), "columns_not_shared": len(table.columns)-len(quality),
            "missing_definition": "Nulls and whitespace-only cells"})

    if table.empty:
        st.info("This dataset has no values to chart.")
        return

    numeric_columns = [column for column in table if numeric_values(table[column]) is not None]
    default_column = table.columns.get_loc("MonthlyCharges") if "MonthlyCharges" in numeric_columns else table.columns.get_loc(numeric_columns[0]) if len(numeric_columns) else 0
    selected = st.selectbox("Column to explore", table.columns, index=default_column)
    values = numeric_values(table[selected]) if selected in numeric_columns else table[selected]
    usable = values[~missing_cells(values)]
    if selected in numeric_columns:
        usable = usable[usable.between(-float("inf"), float("inf"), inclusive="neither")]
    if usable.empty:
        st.info("The selected column has no usable values to chart.")
        return

    if selected in numeric_columns:
        render_histogram(usable, str(selected))
    else:
        render_categories(usable, str(selected))
    render_relationships(table, "overview")


def render_histogram(values: pd.Series, title: str) -> None:
    mean, median, minimum, maximum = st.columns(4)
    mean.metric("Mean", f"{values.mean():,.6g}")
    median.metric("Median", f"{values.median():,.6g}")
    minimum.metric("Minimum", f"{values.min():,.6g}")
    maximum.metric("Maximum", f"{values.max():,.6g}")
    with st.expander("More distribution statistics"):
        sd, q1, q3 = st.columns(3)
        sd.metric("Sample standard deviation", f"{values.std(ddof=1):,.6g}" if len(values) > 1 else "N/A")
        q1.metric("First quartile (25%)", f"{values.quantile(0.25):,.6g}")
        q3.metric("Third quartile (75%)", f"{values.quantile(0.75):,.6g}")

    bins = values.value_counts(bins=30, sort=False)
    histogram = pd.DataFrame({
        "Lower": bins.index.left,
        "Upper": bins.index.right,
        "Count": bins.to_numpy(),
    })
    chart = alt.Chart(histogram).mark_bar().encode(
        x=alt.X("Lower:Q", bin="binned", title=title),
        x2="Upper:Q",
        y=alt.Y("Count:Q", axis=alt.Axis(tickMinStep=1)),
        tooltip=[
            alt.Tooltip("Lower:Q", format=".5~g"),
            alt.Tooltip("Upper:Q", format=".5~g"),
            alt.Tooltip("Count:Q", format=",d"),
        ],
    )
    st.altair_chart(chart, width="stretch")


def render_categories(values: pd.Series, title: str) -> None:
    counts = values.astype("string").value_counts().head(10)
    categories = counts.rename_axis("Value").reset_index(name="Count")
    categories["Percentage"] = categories["Count"] / len(values)
    measure = st.radio("Category measure", ["Count", "Percentage"], horizontal=True)
    chart = alt.Chart(categories).mark_bar().encode(
        x=alt.X(f"{measure}:Q", axis=alt.Axis(format=".0%" if measure == "Percentage" else ",d")),
        y=alt.Y("Value:N", title=title, sort="-x", axis=alt.Axis(labelLimit=260)),
        tooltip=[alt.Tooltip("Value:N", title=title), alt.Tooltip("Count:Q", format=",d")],
    ).properties(height=alt.Step(30))
    st.altair_chart(chart, width="stretch")
    st.caption("Top ten categories. Percentages use all nonmissing values as the denominator.")


def render_relationships(table: pd.DataFrame, key: str) -> None:
    numeric = {column: numeric_values(table[column]) for column in table}
    numeric = {column: values for column, values in numeric.items() if values is not None}
    if len(numeric) < 2:
        return
    with st.expander("Relationships between variables"):
        left, right = st.columns(2)
        x = left.selectbox("Numeric X", list(numeric), key=f"{key}_scatter_x")
        y = right.selectbox("Numeric Y", list(numeric), index=1, key=f"{key}_scatter_y")
        points = pd.DataFrame({"X": numeric[x], "Y": numeric[y]}).dropna()
        if len(points) >= 2 and points.X.nunique() > 1 and points.Y.nunique() > 1:
            correlation = points.X.corr(points.Y)
            st.metric("Pearson correlation", f"{correlation:.3f}")
            st.altair_chart(alt.Chart(points.sample(min(len(points), 2000), random_state=42)).mark_circle(
                opacity=0.4, color="#603f8d"
            ).encode(x=alt.X("X:Q", title=str(x)), y=alt.Y("Y:Q", title=str(y)),
                     tooltip=["X:Q", "Y:Q"]), width="stretch")
            st.caption(f"Correlation uses all {len(points):,} complete pairs. The plot shows up to 2,000 rows.")
        else:
            st.info("Correlation requires two varying numeric columns with at least two complete pairs.")
        categories = [column for column in table if 1 < clean_labels(table[column]).nunique() <= 20]
        if categories:
            group = st.selectbox("Box plot grouping", categories, key=f"{key}_box_group")
            boxes = pd.DataFrame({"Group": clean_labels(table[group]), "Value": numeric[y]}).dropna()
            if not boxes.empty:
                st.altair_chart(alt.Chart(boxes).mark_boxplot(color="#603f8d").encode(
                    x=alt.X("Group:N", title=str(group)), y=alt.Y("Value:Q", title=str(y))
                ), width="stretch")
        st.caption("An association describes variables changing together. Causation requires evidence that changing one variable changes the other, with alternative explanations addressed.")
