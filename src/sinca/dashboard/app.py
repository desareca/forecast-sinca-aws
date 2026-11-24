"""Dashboard Streamlit: navegación armada desde el registro de páginas.

`make dashboard` lo levanta en http://localhost:8501. Se ejecuta como script
(`streamlit run`), sin paquete padre: los imports van absolutos.
"""
from __future__ import annotations

import streamlit as st

from sinca.dashboard.filters import sidebar_header
from sinca.dashboard.registry import sections


def build_navigation() -> dict:
    """Secciones -> páginas de `st.Page`, en el orden del registro."""
    grouped: dict[str, list[st.Page]] = {}
    for section in sections():
        if not section.pages:
            continue
        grouped[section.title] = [
            st.Page(page.render, title=page.title, url_path=page.id)
            for page in section.pages
        ]
    return grouped


def main() -> None:
    st.set_page_config(page_title="SINCA Temuco", layout="wide")
    sidebar_header()
    st.navigation(build_navigation()).run()


main()
