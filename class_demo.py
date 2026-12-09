"""Offline class-demo playback. This module never calls an AI service."""

import hashlib
import json
from pathlib import Path

import streamlit as st

from ai_context import build_chat_payload, encoded_payload


DEMO_DIR = Path(__file__).resolve().with_name("demo")


def demo_contents():
    return (DEMO_DIR / "TelcoChurn.csv").read_bytes()


def render_demo_answers(panel_id):
    path = DEMO_DIR / "openai_answers.json"
    if not path.is_file():
        if panel_id == "overall":
            st.info("Prepared answers are not available yet. All local analysis tools remain usable.")
        return
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.info("The prepared demo answers could not be read. All local analysis tools remain usable.")
        return
    questions = [item for item in record["questions"] if panel_id == "overall" or item["panel"] == panel_id]
    if not questions:
        return
    with st.container(border=True, key=f"class-demo-answers-{panel_id}"):
        st.html('<div class="ai-eyebrow">CLASS DEMO · SAVED OPENAI RESPONSES</div>')
        st.subheader("Prepared questions & answers")
        st.caption(f"Telco Churn · prepared {record['generated_at'][:10]} · {record['model']} · viewing these answers uses no API credit.")
        for item in questions:
            with st.expander(item["title"]):
                st.markdown("**Question sent to OpenAI**")
                st.write(item["question"])
                st.markdown("**Saved OpenAI answer**")
                if item.get("presenter_takeaway"):
                    st.info("Presenter takeaway: " + item["presenter_takeaway"])
                if item.get("answer"):
                    st.write(item["answer"])
                else:
                    st.info(item.get("error") or "No answer was returned for this question.")
                current, _ = build_chat_payload(item["selection"], st.session_state.get("ai_results", {}), item.get("comparison"))
                try:
                    matches = current is not None and hashlib.sha256(encoded_payload(current).encode("utf-8")).hexdigest() == item["context_hash"]
                except ValueError:
                    matches = False
                st.caption("Matches the currently calculated aggregate results." if matches else
                           "Prepared example: the current results or settings differ. This saved answer is not a new explanation of the current settings.")
                if item.get("review_note"):
                    st.caption("Presenter verification: " + item["review_note"])
