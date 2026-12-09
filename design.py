"""Presentation helpers for the local analytics workspace."""

from html import escape

import streamlit as st


NAV_ICONS = {
    "Data Overview": ":material/table_chart:",
    "Customer Churn Explorer": ":material/query_stats:",
    "Linear Regression": ":material/show_chart:",
    "Logistic Regression": ":material/hub:",
    "Confusion Matrix": ":material/grid_on:",
    "Segments & Similarity": ":material/workspaces:",
    "Text & Sentiment": ":material/forum:",
    "AI Overview & Recommendations": ":material/auto_awesome:",
}

SECTION_DESCRIPTIONS = {
    "Data Overview": "Start with the essentials: structure, quality, distributions, and relationships.",
    "Customer Churn Explorer": "Find where customers leave, compare groups, and test the relationship.",
    "Linear Regression": "Understand numeric outcomes and test whether added complexity improves prediction.",
    "Logistic Regression": "Model a binary outcome and interpret the factors associated with its probability.",
    "Confusion Matrix": "Translate predictions into decisions with clear error rates and editable cost assumptions.",
    "Segments & Similarity": "Discover customer profiles, explore similarities, and compare distinct groups.",
    "Text & Sentiment": "Turn comments into patterns while keeping separate text sources clearly labeled.",
    "AI Overview & Recommendations": "Bring your findings together, consider the limitations, and choose a practical next step.",
}


def render_workspace_header(active, navigation, table, filename):
    group = next(group for group, sections in navigation.items() if active in sections)
    stages = []
    for index, label in enumerate(navigation, 1):
        current = ' aria-current="step"' if label == group else ""
        stages.append(f'<span class="workflow-stage"{current}><span class="stage-number">{index:02}</span>{escape(label)}</span>')
    status = ('<span class="dataset-dot" aria-hidden="true"></span>Dataset loaded'
              if table is not None else "Upload a dataset to begin")
    dimensions = f"{len(table):,} rows <span>·</span> {len(table.columns):,} columns" if table is not None else "CSV & Excel supported"
    st.html(f'''
        <header class="toolbox-header">
            <div class="header-topline"><span>BSAN 340 <span class="header-separator">/</span> BUSINESS ANALYTICS</span><span class="workspace-tag">INTERACTIVE WORKSPACE</span></div>
            <div class="header-main">
                <div><h1>Analytics Toolbox</h1><p class="toolbox-subtitle">A clearer path from data to decisions.</p></div>
                <div class="dataset-status"><span class="dataset-status-label">{status}</span><strong>{dimensions}</strong></div>
            </div>
            <div class="workflow" aria-label="Analysis workflow">{''.join(stages)}</div>
            <span class="header-symbol" aria-hidden="true">Σ</span>
        </header>
        <div class="workspace-context"><span>WORKSPACE <span class="context-slash">/</span> {escape(group.upper())}</span><span class="context-dataset" title="{escape(filename or 'No dataset', quote=True)}">{escape(filename or 'No dataset selected')}</span></div>
        <p class="section-description">{SECTION_DESCRIPTIONS[active]}</p>
    ''')
