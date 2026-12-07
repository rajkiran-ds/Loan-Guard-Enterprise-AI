"""
src/utils/ui_theme.py
------------------------
Shared helpers and styling for the UI.
Note: Global page config and main CSS are now handled by app.py.
"""

from __future__ import annotations

import streamlit as st

# Light theme badge styling
_CSS = """
<style>
.lg-badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.4px;
}
.lg-badge-approved { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
.lg-badge-review   { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
.lg-badge-rejected { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
</style>
"""

def apply_theme(page_title: str) -> None:
    # st.set_page_config() REMOVED to fix crash
    st.markdown(_CSS, unsafe_allow_html=True)


def badge(text: str, kind: str) -> str:
    css_class = {"Approved": "lg-badge-approved", "Approved with Review": "lg-badge-review",
                 "Rejected": "lg-badge-rejected"}.get(kind, "lg-badge-review")
    return f'<span class="lg-badge {css_class}">{text}</span>'