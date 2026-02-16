"""KPI card display components."""

import streamlit as st


class KPICards:
    @staticmethod
    def render_row(kpis: dict, columns=4):
        cols = st.columns(columns)
        for i, (label, value) in enumerate(kpis.items()):
            with cols[i % columns]:
                formatted_label = label.replace("_", " ").title()
                if isinstance(value, float):
                    if abs(value) > 1000:
                        display = f"${value:,.0f}"
                    else:
                        display = f"{value:.2f}"
                elif isinstance(value, int):
                    display = f"{value:,}"
                else:
                    display = str(value)
                st.metric(label=formatted_label, value=display)