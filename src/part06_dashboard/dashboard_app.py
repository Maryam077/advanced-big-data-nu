import sys
import os
import sqlite3
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc

# Add base directory to python path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from config.settings import (
    REPORTS_DIR,
    FIGURES_DIR,
    STREAMING_DB_PATH
)

# Initialize Dash App with flatly/dark bootstrap theme
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.SLATE],
    suppress_callback_exceptions=True
)

app.title = "Chicago Crime Incidents Analytics Dashboard"

# Header component
header = dbc.NavbarSimple(
    brand="Chicago Crime Incident Analytics Dashboard",
    brand_href="#",
    color="primary",
    dark=True,
    className="mb-4"
)

# App layout
app.layout = html.Div([
    header,
    dbc.Container([
        dbc.Tabs([
            dbc.Tab(label="Overview & EDA", tab_id="tab-eda"),
            dbc.Tab(label="Arrest Prediction (Classification)", tab_id="tab-classification"),
            dbc.Tab(label="Pattern Grouping (Clustering)", tab_id="tab-clustering"),
            dbc.Tab(label="Real-time Streaming Monitor", tab_id="tab-streaming")
        ], id="tabs", active_tab="tab-eda"),
        html.Div(id="tab-content", className="p-4")
    ], fluid=True)
])

# Helpers to read batch reports safely
def read_report_csv(filename):
    path = REPORTS_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return None

# --- TAB RENDER CALLBACK ---
@app.callback(
    Output("tab-content", "children"),
    Input("tabs", "active_tab")
)
def render_tab_content(active_tab):
    if active_tab == "tab-eda":
        # Load EDA Reports
        crime_dist = read_report_csv("crime_type_distribution.csv")
        arrest_rates = read_report_csv("arrest_rates.csv")
        domestic_rates = read_report_csv("domestic_rates.csv")
        hourly_trend = read_report_csv("hourly_trend.csv")
        day_of_week = read_report_csv("day_of_week_trend.csv")
        district_dist = read_report_csv("district_distribution.csv")
        
        if crime_dist is None:
            return html.Div([
                dbc.Alert("EDA results not found. Please run the EDA pipeline using: python src/part02_eda/eda_analysis.py", color="warning")
            ])
            
        # Total counts
        total_crimes = crime_dist['count'].sum()
        
        # Build Plots
        # 1. Crime types
        fig_types = px.bar(
            crime_dist.head(10), x="count", y="primary_type", orientation='h',
            title="Top 10 Crime Incidents in Chicago",
            color="count", color_continuous_scale="Viridis",
            labels={'count': 'Number of Incidents', 'primary_type': 'Crime Type'}
        )
        fig_types.update_layout(template="plotly_dark", yaxis={'categoryorder':'total ascending'})
        
        # 2. Arrest Rate
        arrest_rates['label'] = arrest_rates['arrest'].map({1: 'Arrests', 0: 'No Arrests'})
        fig_arrest = px.pie(
            arrest_rates, values='count', names='label',
            title="Arrest Rate", color_discrete_sequence=['#5cb85c', '#d9534f']
        )
        fig_arrest.update_layout(template="plotly_dark")
        
        # 3. Hourly line
        fig_hourly = px.line(
            hourly_trend, x="hour", y="count", markers=True,
            title="Incidents by Hour of Day",
            labels={'count': 'Incidents', 'hour': 'Hour of Day'}
        )
        fig_hourly.update_layout(template="plotly_dark")
        
        # 4. Weekly bar
        fig_weekly = px.bar(
            day_of_week, x="day_name", y="count",
            title="Incidents by Day of Week",
            color="count", color_continuous_scale="Cividis"
        )
        fig_weekly.update_layout(template="plotly_dark")

        return html.Div([
            # KPIs Row
            dbc.Row([
                dbc.Col(dbc.Card([
                    dbc.CardBody([
                        html.H4("Total Incidents Analyzed", className="card-title text-center text-muted"),
                        html.H2(f"{total_crimes:,}", className="card-text text-center text-info")
                    ])
                ], color="dark", outline=True), width=4),
                dbc.Col(dbc.Card([
                    dbc.CardBody([
                        html.H4("Arrest Rate", className="card-title text-center text-muted"),
                        html.H2(f"{(arrest_rates[arrest_rates['arrest'] == 1]['count'].values[0] / total_crimes * 100):.2f}%", 
                                className="card-text text-center text-success")
                    ])
                ], color="dark", outline=True), width=4),
                dbc.Col(dbc.Card([
                    dbc.CardBody([
                        html.H4("Domestic Incident Rate", className="card-title text-center text-muted"),
                        html.H2(f"{(domestic_rates[domestic_rates['domestic'] == 1]['count'].values[0] / total_crimes * 100):.2f}%", 
                                className="card-text text-center text-warning")
                    ])
                ], color="dark", outline=True), width=4)
            ], className="mb-4"),
            
            # Graphs Row 1
            dbc.Row([
                dbc.Col(dcc.Graph(figure=fig_types), width=8),
                dbc.Col(dcc.Graph(figure=fig_arrest), width=4)
            ], className="mb-4"),
            
            # Graphs Row 2
            dbc.Row([
                dbc.Col(dcc.Graph(figure=fig_hourly), width=6),
                dbc.Col(dcc.Graph(figure=fig_weekly), width=6)
            ])
        ])

    elif active_tab == "tab-classification":
        metrics_df = read_report_csv("classification_metrics.csv")
        feat_imp = read_report_csv("rf_feature_importances.csv")
        
        if metrics_df is None:
            return html.Div([
                dbc.Alert("Classification metrics not found. Please run the model training pipeline using: python src/part03_classification/classification_models.py", color="warning")
            ])
            
        # Table of models
        table_header = [
            html.Thead(html.Tr([
                html.Th("Classifier Model"), html.Th("Accuracy"), html.Th("Precision"), html.Th("Recall"), html.Th("F1-Score"), html.Th("ROC-AUC")
            ]))
        ]
        
        table_rows = []
        for idx, row in metrics_df.iterrows():
            table_rows.append(html.Tr([
                html.Td(row['Model']),
                html.Td(f"{row['Accuracy']:.4f}"),
                html.Td(f"{row['Precision']:.4f}"),
                html.Td(f"{row['Recall']:.4f}"),
                html.Td(f"{row['F1-Score']:.4f}"),
                html.Td(f"{row['ROC-AUC']:.4f}")
            ]))
            
        table_body = [html.Tbody(table_rows)]
        
        # Feature Importance graph
        fig_imp = None
        if feat_imp is not None:
            fig_imp = px.bar(
                feat_imp.head(15), x="Importance", y="Feature", orientation='h',
                title="Top 15 Feature Importances (Random Forest)",
                color="Importance", color_continuous_scale="Plasma"
            )
            fig_imp.update_layout(template="plotly_dark", yaxis={'categoryorder':'total ascending'})
            
        return html.Div([
            html.H3("Arrest Prediction Performance Comparison", className="mb-4"),
            dbc.Row([
                dbc.Col([
                    dbc.Table(table_header + table_body, bordered=True, hover=True, responsive=True, dark=True, striped=True),
                    dbc.Card([
                        dbc.CardHeader("Classification Key Takeaway"),
                        dbc.CardBody([
                            html.P("In Chicago crime records, the Random Forest and Gradient-Boosted Trees show higher ROC-AUC and Precision than Logistic Regression.", className="card-text"),
                            html.P("Crucial features determining whether a crime leads to an arrest are the FBI classification codes (e.g. Narcotics violations lead directly to arrest) and primary crime types.", className="card-text")
                        ])
                    ], color="info", outline=True, className="mt-3")
                ], width=6),
                dbc.Col([
                    dcc.Graph(figure=fig_imp) if fig_imp else html.Div("No Feature Importance graph found.")
                ], width=6)
            ])
        ])

    elif active_tab == "tab-clustering":
        cluster_profiles = read_report_csv("cluster_profiles.csv")
        comp_df = read_report_csv("clustering_comparison.csv")
        
        if cluster_profiles is None:
            return html.Div([
                dbc.Alert("Clustering reports not found. Please run clustering modeling using: python src/part04_clustering/clustering_models.py", color="warning")
            ])
            
        # Build cluster profiles Table
        table_header = [
            html.Thead(html.Tr([
                html.Th("Cluster ID"), html.Th("Size (Count)"), html.Th("Percentage"), 
                html.Th("Avg Arrest Rate"), html.Th("Avg Domestic Rate"), html.Th("Avg Hour"), html.Th("Top Offense")
            ]))
        ]
        
        table_rows = []
        for idx, row in cluster_profiles.iterrows():
            table_rows.append(html.Tr([
                html.Td(int(row['prediction'])),
                html.Td(f"{int(row['count']):,}"),
                html.Td(f"{row['percentage']:.1f}%"),
                html.Td(f"{row['avg_arrest_rate']*100:.1f}%"),
                html.Td(f"{row['avg_domestic_rate']*100:.1f}%"),
                html.Td(f"{row['avg_hour']:.1f} (hour)"),
                html.Td(row['top_crime_type'])
            ]))
            
        table_body = [html.Tbody(table_rows)]
        
        # Silhouette comparison
        fig_comp = px.bar(
            comp_df, x="Model", y="Silhouette Score", 
            title="Clustering Model Quality Comparison (Silhouette Score)",
            color="Silhouette Score", color_continuous_scale="Purples"
        )
        fig_comp.update_layout(template="plotly_dark")
        
        return html.Div([
            html.H3("Cluster Behaviors and Crime Group Profiling", className="mb-4"),
            dbc.Row([
                dbc.Col([
                    html.H5("K-Means Cluster Profiling"),
                    dbc.Table(table_header + table_body, bordered=True, hover=True, dark=True, striped=True),
                    dbc.Card([
                        dbc.CardHeader("Cluster Characteristics Notes"),
                        dbc.CardBody([
                            html.Li("Domestic Violence Cluster: Characterized by ~100% domestic rate, usually occurs at residences/apartments."),
                            html.Li("Narcotics / Prostitution Cluster: High arrest rate (~95%+), concentrated in street beats."),
                            html.Li("Property Crime (Theft) Cluster: Low arrest rate (<5%), high volume, primarily daytime occurrences."),
                            html.Li("Late Night Public Crime: Occurs mostly outdoors between 10 PM and 4 AM, medium arrest rates.")
                        ])
                    ], color="dark", outline=True, className="mt-3")
                ], width=7),
                dbc.Col([
                    dcc.Graph(figure=fig_comp)
                ], width=5)
            ])
        ])

    elif active_tab == "tab-streaming":
        return html.Div([
            html.H3("Real-Time Incident Stream Monitor", className="mb-2"),
            html.P("This monitor polls Flink streaming results from the SQLite database every 2 seconds.", className="text-muted mb-4"),
            
            # Live Graphs
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Crime Ingestion Rate (Tumbling Window)"),
                        dbc.CardBody([
                            dcc.Graph(id="live-crime-rate-graph")
                        ])
                    ])
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Domestic Crime Window Count"),
                        dbc.CardBody([
                            dcc.Graph(id="live-domestic-graph")
                        ])
                    ])
                ], width=6)
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Arrests Count by Police District (Sliding Window)"),
                        dbc.CardBody([
                            dcc.Graph(id="live-district-arrests-graph")
                        ])
                    ])
                ], width=12)
            ]),
            
            # Polling Timer
            dcc.Interval(
                id="streaming-polling-timer",
                interval=2000, # 2 seconds in milliseconds
                n_intervals=0
            )
        ])

# --- LIVE STREAMING GRAPH UPDATER CALLBACK ---
@app.callback(
    [Output("live-crime-rate-graph", "figure"),
     Output("live-domestic-graph", "figure"),
     Output("live-district-arrests-graph", "figure")],
    Input("streaming-polling-timer", "n_intervals")
)
def update_live_streaming_graphs(n):
    # Empty default figures in case DB is not available or empty
    empty_fig = go.Figure()
    empty_fig.update_layout(
        template="plotly_dark",
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[{"text": "No live streaming data found yet. Start Kafka, Flink and the producer.", "xref": "paper", "yref": "paper", "showarrow": False, "font": {"size": 14}}]
    )
    
    if not STREAMING_DB_PATH.exists():
        return empty_fig, empty_fig, empty_fig
        
    try:
        conn = sqlite3.connect(STREAMING_DB_PATH)
        
        # Query 1: Crime counts line chart
        df_crimes = pd.read_sql_query(
            "SELECT window_end, metric_value FROM streaming_metrics WHERE metric_name = 'crime_count' ORDER BY window_end DESC LIMIT 20", 
            conn
        )
        
        # Query 2: Domestic counts line chart
        df_domestic = pd.read_sql_query(
            "SELECT window_end, metric_value FROM streaming_metrics WHERE metric_name = 'domestic_count' ORDER BY window_end DESC LIMIT 20", 
            conn
        )
        
        # Query 3: District arrests counts bar chart
        df_districts = pd.read_sql_query(
            "SELECT key_field as district, metric_value FROM streaming_metrics WHERE metric_name = 'district_arrests' ORDER BY metric_value DESC LIMIT 15", 
            conn
        )
        conn.close()
    except Exception as e:
        print(f"Error querying live db: {e}")
        return empty_fig, empty_fig, empty_fig
        
    # Build live figures
    # Figure 1: Crime rates line chart
    if not df_crimes.empty:
        # Sort ascending for time series line graph
        df_crimes = df_crimes.sort_values(by='window_end')
        fig_crimes = px.line(
            df_crimes, x="window_end", y="metric_value", markers=True,
            labels={'metric_value': 'Incidents Count', 'window_end': 'Window Time'},
            color_discrete_sequence=['#4287f5']
        )
        fig_crimes.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20))
    else:
        fig_crimes = empty_fig
        
    # Figure 2: Domestic rates line chart
    if not df_domestic.empty:
        df_domestic = df_domestic.sort_values(by='window_end')
        fig_domestic = px.area(
            df_domestic, x="window_end", y="metric_value",
            labels={'metric_value': 'Domestic Count', 'window_end': 'Window Time'},
            color_discrete_sequence=['#f54275']
        )
        fig_domestic.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20))
    else:
        fig_domestic = empty_fig
        
    # Figure 3: District arrests bar chart
    if not df_districts.empty:
        fig_districts = px.bar(
            df_districts, x="district", y="metric_value",
            labels={'metric_value': 'Arrests count', 'district': 'Police District ID'},
            color="metric_value", color_continuous_scale="Reds"
        )
        fig_districts.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20))
    else:
        fig_districts = empty_fig
        
    return fig_crimes, fig_domestic, fig_districts

if __name__ == "__main__":
    app.run_server(host="0.0.0.0", port=8050, debug=False)
