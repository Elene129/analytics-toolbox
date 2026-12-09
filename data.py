from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd


def clean_labels(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().replace("", pd.NA)


def numeric_values(values: pd.Series) -> pd.Series | None:
    if pd.api.types.is_bool_dtype(values):
        return None
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float).replace([float("inf"), float("-inf")], float("nan"))
    labels = clean_labels(values)
    converted = pd.to_numeric(labels, errors="coerce")
    if labels.notna().any() and converted[labels.notna()].notna().all():
        return converted.astype(float).replace([float("inf"), float("-inf")], float("nan"))
    return None


def predictor_columns(table: pd.DataFrame, outcome: str | None) -> list[str]:
    columns = []
    response = clean_labels(table[outcome]) if outcome is not None else pd.Series(pd.NA, index=table.index, dtype="string")
    leakage_names = {"churnreason", "churnscore", "churnvalue", "churnlabel", "churncategory", "customerstatus"}
    for column in table:
        name = "".join(character for character in str(column).lower() if character.isalnum())
        if column == outcome or name == "id" or name.endswith("id") or name in leakage_names:
            continue
        labels = clean_labels(table[column])
        if labels.notna().sum() > 2 and labels.nunique() == labels.notna().sum() and numeric_values(table[column]) is None:
            continue
        pairs = pd.DataFrame({"x": labels, "y": response}).dropna()
        if response.nunique() == 2 and labels.nunique() == 2 and not pairs.empty:
            if pairs.groupby("x")["y"].nunique().max() == 1:
                continue
        columns.append(column)
    return columns


SAMPLE_CSV = """date,region,channel,orders,revenue
2026-01-05,Central,Online,12,540
2026-01-06,East,Retail,8,375
2026-01-07,West,Online,19,860
2026-01-08,Central,Retail,9,
2026-01-09,East,Online,15,710
2026-01-10,West,Retail,11,495
2026-01-11,Central,Online,14,635
2026-01-12,East,Retail,7,305
"""


def load_table(filename: str, contents: bytes) -> pd.DataFrame:
    if Path(filename).suffix.lower() == ".xlsx":
        return pd.read_excel(BytesIO(contents), engine="openpyxl")
    return pd.read_csv(BytesIO(contents))


def sample_table() -> pd.DataFrame:
    return pd.read_csv(StringIO(SAMPLE_CSV))


def profile_table(table: pd.DataFrame) -> dict:
    # Limit the size of the context on wide datasets.
    columns = table.iloc[:, :60]
    return {
        "row_count": len(table),
        "column_count": len(table.columns),
        "columns_omitted": len(table.columns) - len(columns.columns),
        "columns": [
            {"name": str(name)[:120], "type": str(dtype), "missing": int(missing)}
            for name, dtype, missing in zip(
                columns.columns, columns.dtypes, columns.isna().sum()
            )
        ],
    }
