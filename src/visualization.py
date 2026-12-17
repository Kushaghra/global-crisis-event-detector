"""Static HTML report (works in Colab) and a live Dash dashboard (local)."""
from typing import Dict, List

import pandas as pd
import plotly.express as px

COLUMNS = ["timestamp", "source", "event_type", "confidence", "humanitarian",
           "locations", "latitude", "longitude", "text"]


def to_frame(events: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(events)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = None
    return df[COLUMNS]


def make_map(df: pd.DataFrame):
    located = df.dropna(subset=["latitude", "longitude"])
    if located.empty:
        fig = px.scatter_geo(title="No geolocated events yet")
    else:
        fig = px.scatter_geo(
            located, lat="latitude", lon="longitude", color="event_type",
            hover_data=["humanitarian", "confidence", "locations"],
            title="Detected crisis events", projection="natural earth",
        )
    fig.update_layout(height=500, margin=dict(l=0, r=0, t=40, b=0))
    return fig


def make_distribution(df: pd.DataFrame, column: str = "event_type"):
    counts = df[column].value_counts().reset_index()
    counts.columns = [column, "count"]
    return px.bar(counts, x=column, y="count", title=f"Events by {column.replace('_', ' ')}")


def save_report(events: List[Dict], path: str) -> None:
    """Write one self-contained HTML file with the map and both charts."""
    df = to_frame(events)
    figs = [make_map(df), make_distribution(df, "event_type")]
    if df["humanitarian"].notna().any():
        figs.append(make_distribution(df, "humanitarian"))
    with open(path, "w") as f:
        f.write("<html><head><meta charset='utf-8'><title>Crisis events</title></head><body>")
        for i, fig in enumerate(figs):
            f.write(fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
        f.write(df.drop(columns=["latitude", "longitude"]).head(50).to_html(index=False))
        f.write("</body></html>")


class CrisisEventDashboard:
    """Live dashboard: refreshes every few seconds from an in-memory event list."""

    def __init__(self, max_events: int = 1000):
        from dash import Dash, Input, Output, dash_table, dcc, html

        self.events: List[Dict] = []
        self.max_events = max_events
        self.app = Dash(__name__)
        self.app.layout = html.Div([
            html.H1("Global Crisis Event Monitor"),
            dcc.Graph(id="map"),
            dcc.Graph(id="dist"),
            dash_table.DataTable(id="table", page_size=10,
                                 style_cell={"textAlign": "left", "whiteSpace": "normal"}),
            dcc.Interval(id="tick", interval=3000),
        ])

        @self.app.callback(
            [Output("map", "figure"), Output("dist", "figure"), Output("table", "data")],
            [Input("tick", "n_intervals")],
        )
        def refresh(_):
            df = to_frame(self.events)
            table = df.drop(columns=["latitude", "longitude"]).head(50).to_dict("records")
            return make_map(df), make_distribution(df), table

    def update_events(self, events: List[Dict]) -> None:
        self.events = (list(events) + self.events)[: self.max_events]

    def run(self, host: str = "127.0.0.1", port: int = 8050) -> None:
        print(f"Dashboard at http://{host}:{port}")
        self.app.run(host=host, port=port, debug=False)
