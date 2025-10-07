import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, html, dcc
from dash.dependencies import Input, Output
import pandas as pd
from typing import List, Dict
import json

class CrisisEventDashboard:
    def __init__(self):
        self.app = Dash(__name__)
        self.events_df = pd.DataFrame()
        self.setup_layout()
        self.setup_callbacks()

    def setup_layout(self):
        """Setup the dashboard layout"""
        self.app.layout = html.Div([
            html.H1("Global Crisis Event Monitor"),
            
            # Map
            html.Div([
                dcc.Graph(id='world-map')
            ]),
            
            # Event Type Distribution
            html.Div([
                dcc.Graph(id='event-distribution')
            ]),
            
            # Recent Events Table
            html.Div([
                html.H3("Recent Events"),
                html.Table(id='events-table')
            ]),
            
            # Update interval
            dcc.Interval(
                id='interval-component',
                interval=5*1000,  # 5 seconds
                n_intervals=0
            )
        ])

    def setup_callbacks(self):
        """Setup dashboard callbacks"""
        @self.app.callback(
            [Output('world-map', 'figure'),
             Output('event-distribution', 'figure'),
             Output('events-table', 'children')],
            [Input('interval-component', 'n_intervals')]
        )
        def update_dashboard(n):
            return (
                self.create_map(),
                self.create_event_distribution(),
                self.create_events_table()
            )

    def create_map(self) -> go.Figure:
        """Create world map with event locations"""
        fig = px.scatter_mapbox(
            self.events_df,
            lat='latitude',
            lon='longitude',
            color='event_type',
            hover_data=['event_type', 'confidence', 'timestamp'],
            zoom=1
        )
        
        fig.update_layout(mapbox_style="open-street-map")
        return fig

    def create_event_distribution(self) -> go.Figure:
        """Create event type distribution chart"""
        event_counts = self.events_df['event_type'].value_counts()
        
        fig = px.bar(
            x=event_counts.index,
            y=event_counts.values,
            title="Event Type Distribution"
        )
        return fig

    def create_events_table(self) -> html.Table:
        """Create table of recent events"""
        recent_events = self.events_df.head(10)
        
        header = [html.Tr([html.Th(col) for col in recent_events.columns])]
        rows = [
            html.Tr([html.Td(recent_events.iloc[i][col]) for col in recent_events.columns])
            for i in range(len(recent_events))
        ]
        
        return html.Table(header + rows)

    def update_events(self, events: List[Dict]):
        """Update events data"""
        new_events = pd.DataFrame(events)
        self.events_df = pd.concat([new_events, self.events_df]).reset_index(drop=True)
        # Keep only recent events (last 24 hours)
        self.events_df = self.events_df.iloc[:1000]  # Limit to 1000 most recent events

    def run(self, host: str = "localhost", port: int = 8050):
        """Run the dashboard"""
        print(f"Starting dashboard at http://{host}:{port}")
        self.app.run_server(debug=False, host=host, port=port, use_reloader=False)