"""
LogiAI - Analytics & Deep-Dive Diagnostics Module
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.config import THEME, TRANSPORTATION_MODES, WEATHER_CONDITIONS

def plot_weather_impact(df: pd.DataFrame):
    """Bar chart of average risk score and breach rate across weather conditions."""
    grp = df.groupby("weather_condition").agg(
        avg_risk=("risk_score", "mean"),
        breach_rate=("sla_breach", "mean"),
        count=("shipment_id", "count")
    ).reset_index()

    # Sort logically by severity
    order = ["Clear", "Rain", "Fog", "Snow", "Heavy Rain", "Storm"]
    grp["order"] = grp["weather_condition"].map(lambda x: order.index(x) if x in order else 99)
    grp = grp.sort_values("order")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=grp["weather_condition"],
        y=grp["avg_risk"],
        name="Avg Risk Score (1-10)",
        marker_color="#F97316",
        yaxis="y1"
    ))
    fig.add_trace(go.Scatter(
        x=grp["weather_condition"],
        y=grp["breach_rate"] * 100,
        name="SLA Breach Rate (%)",
        mode="lines+markers",
        line=dict(color="#EF4444", width=3),
        marker=dict(size=8, color="#DC2626"),
        yaxis="y2"
    ))

    fig.update_layout(
        title="<b>Weather Impact on Risk Score & SLA Breaches</b>",
        yaxis=dict(title="Avg Risk Score", range=[0, 11], showgrid=True, gridcolor="#F1F5F9"),
        yaxis2=dict(title="SLA Breach Rate (%)", overlaying="y", side="right", range=[0, 105]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        margin=dict(t=45, b=45, l=45, r=45),
        height=360
    )
    return fig

def plot_traffic_impact(df: pd.DataFrame):
    """Impact of traffic congestion on road freight delays."""
    road_df = df[df["transportation_mode"] == "Road"]
    if road_df.empty:
        road_df = df
        
    grp = road_df.groupby("traffic_congestion").agg(
        avg_delay=("actual_delivery_days", lambda x: np.mean(x - road_df.loc[x.index, "expected_delivery_days"])),
        breach_pct=("sla_breach", lambda x: np.mean(x) * 100)
    ).reset_index()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"Level {lvl}" for lvl in grp["traffic_congestion"]],
        y=grp["avg_delay"],
        name="Avg Extra Delay (Days)",
        marker_color="#2563EB"
    ))
    fig.add_trace(go.Scatter(
        x=[f"Level {lvl}" for lvl in grp["traffic_congestion"]],
        y=grp["breach_pct"],
        name="SLA Breach %",
        mode="lines+markers",
        line=dict(color="#F59E0B", width=3),
        yaxis="y2"
    ))

    fig.update_layout(
        title="<b>Traffic Congestion Severity vs Road Delay</b>",
        yaxis=dict(title="Delay Days", showgrid=True, gridcolor="#F1F5F9"),
        yaxis2=dict(title="Breach %", overlaying="y", side="right", range=[0, 105]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        margin=dict(t=45, b=45, l=45, r=45),
        height=360
    )
    return fig

def plot_factor_radar_comparison(df: pd.DataFrame):
    """Radar chart comparing multi-factor disruption profiles across modes."""
    factors = [
        "Weather Severity", "Traffic Congestion", "Port Congestion",
        "Geopolitical Risk", "Carrier Hist Delay"
    ]

    fig = go.Figure()

    mode_colors = {
        "Road": "#2563EB",
        "Air": "#0284C7",
        "Sea": "#0D9488",
        "Rail": "#7C3AED"
    }

    for mode in TRANSPORTATION_MODES:
        sub = df[df["transportation_mode"] == mode]
        if sub.empty:
            continue
        vals = [
            sub["weather_severity"].mean() / 5.0 * 10,
            sub["traffic_congestion"].mean() / 5.0 * 10,
            sub["port_congestion"].mean() / 5.0 * 10,
            sub["geopolitical_risk"].mean() / 5.0 * 10,
            (sub["historical_delay"].mean() / 6.0) * 10
        ]
        # Close the loop
        vals_closed = vals + [vals[0]]
        factors_closed = factors + [factors[0]]

        fig.add_trace(go.Scatterpolar(
            r=vals_closed,
            theta=factors_closed,
            fill='toself',
            name=mode,
            line=dict(color=mode_colors.get(mode, "#2563EB"), width=2),
            opacity=0.65
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 10], showticklabels=True, tickfont=dict(size=9))
        ),
        title="<b>Multi-Factor Disruption Footprint by Mode (Scaled 0-10)</b>",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        margin=dict(t=45, b=45, l=45, r=45),
        height=380
    )
    return fig

def render_analytics_page(df: pd.DataFrame):
    """Renders the comprehensive supply chain analytics page."""
    st.title("📈 Supply Chain Network Analytics & Risk Disruption Modeling")
    st.caption("Root-cause correlations across multi-modal logistics")
    st.write("")

    # Top high-level KPIs for analytics
    with st.container(border=True):
        a_col1, a_col2, a_col3, a_col4 = st.columns(4)
        avg_score = df["risk_score"].mean()
        breach_rate = df["sla_breach"].mean() * 100
        avg_dist = df["shipment_distance"].mean()
        high_risk_routes = len(df[df["risk_score"] >= 8])

        with a_col1:
            st.metric("Average Risk Score", f"{avg_score:.2f} / 10", delta=f"{avg_score - 5.0:.1f} vs baseline")
        with a_col2:
            st.metric("Network SLA Breach Rate", f"{breach_rate:.1f}%", delta=f"-1.8% vs last month")
        with a_col3:
            st.metric("Avg Haul Distance", f"{avg_dist:,.0f} km")
        with a_col4:
            st.metric("High-Risk Shipments", f"{high_risk_routes} active", delta="Requires dispatch intervention", delta_color="inverse")

    st.write("")

    # Visual Diagnostics Charts (Side-by-side)
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.plotly_chart(plot_weather_impact(df), use_container_width=True, config={"displayModeBar": False})

    with c2:
        with st.container(border=True):
            st.plotly_chart(plot_traffic_impact(df), use_container_width=True, config={"displayModeBar": False})

    st.write("")

    # Radar Disruption Footprint Comparison
    with st.container(border=True):
        st.plotly_chart(plot_factor_radar_comparison(df), use_container_width=True, config={"displayModeBar": False})
