from hashlib import sha256
from pathlib import Path
import os
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import streamlit as st
from openpyxl.utils.exceptions import InvalidFileException

from churn import render_churn_explorer
from data import load_table, profile_table, sample_table
from linear_regression import render_linear_regression
from overview import render_data_overview
from regression import render_confusion_matrix, render_logistic_regression
from segments import render_segments
from text_analysis import render_text_analysis
from theory import render_theory
from ai_context import begin_results
from assistant import render_local_assistant, render_overview_assistant
from design import NAV_ICONS, render_workspace_header
from class_demo import demo_contents, render_demo_answers
from results_view import begin_result_views, render_overall_findings


st.set_page_config(page_title="Analytics Toolbox", page_icon="📊", layout="wide")
st.html(Path(__file__).with_name("workspace.css"))

NAVIGATION = {
    "Explore": ["Data Overview", "Customer Churn Explorer"],
    "Model & Decide": ["Linear Regression", "Logistic Regression", "Confusion Matrix"],
    "Discover": ["Segments & Similarity", "Text & Sentiment"],
    "Review & Act": ["AI Overview & Recommendations"],
}
SECTIONS = [label for labels in NAVIGATION.values() for label in labels]
if st.session_state.get("toolbox_section") == "Data & AI":
    st.session_state.toolbox_section = "AI Overview & Recommendations"
if st.session_state.get("toolbox_section") not in SECTIONS:
    st.session_state.toolbox_section = SECTIONS[0]


def select_section(label: str) -> None:
    st.session_state.toolbox_section = label


with st.sidebar:
    st.html('''
        <div class="sidebar-brand">
            <span class="brand-mark" aria-hidden="true">Σ</span>
            <div><strong>BSAN 340</strong><span>Analytics workspace</span></div>
        </div>
    ''')
    with st.container(key="sidebar-navigation"):
        for index, (group, labels) in enumerate(NAVIGATION.items(), 1):
            st.html(f'<p class="nav-group"><span>{index:02}</span>{group}</p>')
            for label in labels:
                st.button(label, key=f"nav_{label}", width="stretch",
                          icon=NAV_ICONS[label],
                          type="primary" if st.session_state.toolbox_section == label else "secondary",
                          on_click=select_section, args=(label,))
    st.divider()
    st.header("Dataset")
    upload = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
    use_sample = st.checkbox("Use sample sales data", disabled=upload is not None or st.session_state.get("use_class_demo", False))
    use_demo = st.checkbox("Use Telco class demo", key="use_class_demo",
                           value=os.getenv("TOOLBOX_CLASS_DEMO") == "1", disabled=upload is not None or use_sample)
    if use_demo and upload is None:
        st.caption("Telco demo data loaded. Prepared OpenAI answers are available.")

    source = None
    contents = None
    dataset_name = None
    if upload is not None:
        contents = upload.getvalue()
        dataset_name = upload.name
        source = ("upload", upload.name, sha256(contents).hexdigest())
    elif use_demo:
        try:
            contents = demo_contents()
        except OSError:
            st.error("The class demo CSV is missing. Upload your Telco CSV or use the sample data.")
        else:
            dataset_name = "TelcoChurn.csv"
            source = ("class_demo", sha256(contents).hexdigest())
    elif use_sample:
        dataset_name = "Sample sales data"
        source = ("sample",)

    if "messages" not in st.session_state or source != st.session_state.get("source"):
        st.session_state.update(source=source, table=None, profile=None, messages=[], load_error=False)
        try:
            if contents is not None:
                table = load_table(dataset_name, contents)
            elif use_sample:
                table = sample_table()
            else:
                table = None
            if table is not None:
                st.session_state.update(table=table, profile=profile_table(table))
        except (ValueError, OSError, KeyError, BadZipFile, InvalidFileException, ParseError):
            st.session_state.load_error = True

    table = st.session_state.table
    if st.session_state.load_error:
        st.error("This file could not be read. Try a UTF-8 CSV or a valid .xlsx workbook.")
    elif table is not None:
        st.divider()
        st.caption("Active dataset")
        st.text(dataset_name)
        st.caption(f"{len(table):,} rows · {len(table.columns):,} columns")

render_workspace_header(st.session_state.toolbox_section, NAVIGATION, table,
                        dataset_name)
data_overview, churn_explorer, linear_regression, logistic_regression, confusion_matrix, segments, text_sentiment, ai_overview = st.tabs(
    SECTIONS, key="toolbox_section", on_change="rerun"
)
begin_results()
begin_result_views()

with data_overview:
    st.subheader("Data Overview")
    render_data_overview(table, result_panel=st.container(key="results-overview"))

with churn_explorer:
    st.subheader("Customer Churn Explorer")
    render_churn_explorer(table, result_panel=st.container(key="results-churn"))

with linear_regression:
    st.subheader("Linear Regression")
    render_linear_regression(table, source, result_panel=st.container(key="results-linear"))

with logistic_regression:
    st.subheader("Logistic Regression")
    evaluation = render_logistic_regression(table, source, result_panel=st.container(key="results-logistic"))

with confusion_matrix:
    st.subheader("Confusion Matrix")
    render_confusion_matrix(evaluation, result_panel=st.container(key="results-confusion"))

with segments:
    st.subheader("Segments & Similarity")
    render_segments(table, source, result_panel=st.container(key="results-segments"))

with text_sentiment:
    st.subheader("Text & Sentiment")
    render_text_analysis(result_panel=st.container(key="results-sentiment"))

# Fill contextual panels after every current aggregate has been published.
# Tools stay mounted; navigation never refits models or submits AI requests.
for tab, panel_id, kinds, comparison in [
    (data_overview, "overview", ["overview"], None),
    (churn_explorer, "churn", ["churn", "chi_square"], None),
    (linear_regression, "linear", ["linear"], "Linear regression"),
    (logistic_regression, "logistic", ["logistic"], "Logistic regression"),
    (confusion_matrix, "confusion", ["confusion"], None),
    (segments, "segments", ["segments"], None),
    (text_sentiment, "sentiment", ["sentiment"], None),
]:
    with tab:
        if use_demo and upload is None:
            render_demo_answers(panel_id)
        render_local_assistant(panel_id, source, kinds, comparison)

with ai_overview:
    st.subheader("AI Overview & Recommendations")
    render_overall_findings()
    render_theory("data_ai")
    if use_demo and upload is None:
        render_demo_answers("overall")
    render_overview_assistant(source, show_heading=False)
