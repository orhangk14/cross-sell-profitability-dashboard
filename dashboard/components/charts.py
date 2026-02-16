"""Reusable chart factories."""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np


class ChartFactory:

    @staticmethod
    def histogram(df, col, title, color=None, nbins=50):
        fig = px.histogram(df, x=col, nbins=nbins, title=title, color_discrete_sequence=[color or "#1f77b4"])
        fig.update_layout(height=400)
        return fig

    @staticmethod
    def scatter(df, x, y, color=None, title="", hover_data=None):
        fig = px.scatter(df, x=x, y=y, color=color, title=title,
                         hover_data=hover_data, opacity=0.6)
        fig.update_layout(height=500)
        return fig

    @staticmethod
    def bar(df, x, y, title="", color=None, orientation="v"):
        fig = px.bar(df, x=x, y=y, title=title, color=color, orientation=orientation)
        fig.update_layout(height=400)
        return fig

    @staticmethod
    def heatmap(df, x, y, z, title=""):
        pivot = df.pivot_table(index=y, columns=x, values=z, aggfunc="mean")
        fig = px.imshow(pivot, title=title, aspect="auto", color_continuous_scale="RdYlGn")
        fig.update_layout(height=500)
        return fig

    @staticmethod
    def pie(df, names, values, title=""):
        fig = px.pie(df, names=names, values=values, title=title)
        fig.update_layout(height=400)
        return fig

    @staticmethod
    def revenue_cost_waterfall(avg_revenue_components, avg_cost_components):
        labels = list(avg_revenue_components.keys()) + list(avg_cost_components.keys()) + ["Profit"]
        values = list(avg_revenue_components.values()) + [-v for v in avg_cost_components.values()]
        profit = sum(avg_revenue_components.values()) - sum(avg_cost_components.values())
        values.append(profit)

        measures = ["relative"] * (len(avg_revenue_components) + len(avg_cost_components)) + ["total"]

        fig = go.Figure(go.Waterfall(
            name="P&L", orientation="v",
            measure=measures, x=labels, y=values,
            increasing={"marker": {"color": "#2ca02c"}},
            decreasing={"marker": {"color": "#d62728"}},
            totals={"marker": {"color": "#1f77b4"}},
        ))
        fig.update_layout(title="Revenue vs Cost Breakdown (Average per Customer)", height=450)
        return fig