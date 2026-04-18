"""
Data Explorer page
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
sys.path.insert(0, "..")
from utils.data_utils import load_data, profile_data, get_sample_datasets

PLOTLY_TEMPLATE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,15,26,0.8)",
    font=dict(color="#e2e8f0", family="Space Grotesk"),
    colorway=["#6366f1", "#34d399", "#fbbf24", "#60a5fa", "#f472b6"],
    xaxis=dict(gridcolor="rgba(99,102,241,0.1)"),
    yaxis=dict(gridcolor="rgba(99,102,241,0.1)"),
)


def show_explorer():
    st.markdown("## 📈 Data Explorer")
    st.markdown("Visualize distributions, correlations, and relationships in your data.")

    # Load data
    if "df" not in st.session_state:
        uploaded = st.file_uploader("Upload CSV/Excel", type=["csv", "xlsx"])
        if uploaded:
            df = load_data(uploaded)
            if df is not None:
                st.session_state["df"] = df
        else:
            samples = get_sample_datasets()
            if st.button("Load Sample (Churn) Dataset"):
                st.session_state["df"] = samples["🏦 Customer Churn"]["df"]
                st.rerun()
            st.info("Upload data or load a sample to explore.")
            return

    df = st.session_state["df"]
    
    # Data profile
    st.markdown("### 📋 Data Profile")
    profile = profile_data(df)
    
    # Heatmap-style missing data
    missing_pct = df.isnull().mean() * 100
    cols_with_missing = missing_pct[missing_pct > 0]
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", len(df.columns))
    col3.metric("Missing Values", f"{df.isnull().sum().sum():,} ({df.isnull().mean().mean()*100:.1f}%)")
    
    st.dataframe(profile, use_container_width=True, height=250)
    
    st.markdown("---")
    
    # Visualizations
    st.markdown("### 🎨 Visualize")
    
    tab_dist, tab_corr, tab_scatter, tab_cat = st.tabs([
        "📊 Distributions", "🔗 Correlations", "⚡ Scatter Matrix", "📑 Category Analysis"
    ])
    
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    
    with tab_dist:
        if not num_cols:
            st.info("No numeric columns found.")
        else:
            col_select = st.selectbox("Select column", num_cols)
            hue = st.selectbox("Color by (optional)", ["None"] + cat_cols)
            
            if hue == "None":
                fig = px.histogram(df, x=col_select, nbins=30, marginal="box",
                                   color_discrete_sequence=["#6366f1"])
            else:
                fig = px.histogram(df, x=col_select, color=hue, nbins=30, marginal="box",
                                   barmode="overlay", opacity=0.7)
            
            fig.update_layout(**PLOTLY_TEMPLATE, title=f"Distribution of {col_select}",
                              height=400, margin=dict(l=0,r=0,t=40,b=0))
            st.plotly_chart(fig, use_container_width=True)
    
    with tab_corr:
        if len(num_cols) < 2:
            st.info("Need at least 2 numeric columns for correlation.")
        else:
            corr = df[num_cols].corr()
            fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                            color_continuous_scale=["#1e1b4b", "#0f0f1a", "#6366f1", "#34d399"],
                            zmin=-1, zmax=1, title="Correlation Matrix")
            fig.update_layout(**PLOTLY_TEMPLATE, height=max(350, len(num_cols) * 50),
                              margin=dict(l=0,r=0,t=40,b=0))
            st.plotly_chart(fig, use_container_width=True)
            
            # Top correlations
            corr_pairs = []
            for i in range(len(corr.columns)):
                for j in range(i+1, len(corr.columns)):
                    corr_pairs.append({
                        "Feature 1": corr.columns[i],
                        "Feature 2": corr.columns[j],
                        "Correlation": round(corr.iloc[i, j], 3),
                        "Strength": "Strong" if abs(corr.iloc[i, j]) > 0.7 else ("Moderate" if abs(corr.iloc[i, j]) > 0.4 else "Weak")
                    })
            corr_df = pd.DataFrame(corr_pairs).sort_values("Correlation", key=abs, ascending=False)
            st.markdown("**Strongest Correlations**")
            st.dataframe(corr_df.head(10), use_container_width=True)
    
    with tab_scatter:
        if len(num_cols) < 2:
            st.info("Need at least 2 numeric columns.")
        else:
            x_col = st.selectbox("X axis", num_cols, key="sc_x")
            y_col = st.selectbox("Y axis", num_cols, index=min(1, len(num_cols)-1), key="sc_y")
            color_col = st.selectbox("Color", ["None"] + cat_cols + num_cols, key="sc_color")
            
            color = None if color_col == "None" else color_col
            fig = px.scatter(df, x=x_col, y=y_col, color=color,
                             trendline="ols" if color is None else None,
                             opacity=0.7, size_max=10,
                             color_discrete_sequence=["#6366f1", "#34d399", "#fbbf24", "#60a5fa"])
            fig.update_layout(**PLOTLY_TEMPLATE, title=f"{x_col} vs {y_col}",
                              height=420, margin=dict(l=0,r=0,t=40,b=0))
            st.plotly_chart(fig, use_container_width=True)
    
    with tab_cat:
        if not cat_cols:
            st.info("No categorical columns found.")
        else:
            cat_col = st.selectbox("Category column", cat_cols, key="cat_col")
            val_col = st.selectbox("Value to aggregate", ["Count"] + num_cols, key="cat_val")
            agg = st.radio("Aggregation", ["Count", "Mean", "Sum", "Median"], horizontal=True)
            
            if val_col == "Count" or agg == "Count":
                agg_df = df[cat_col].value_counts().reset_index()
                agg_df.columns = [cat_col, "Count"]
                y_axis = "Count"
                agg_df_plot = agg_df
            else:
                agg_df_plot = df.groupby(cat_col)[val_col].agg(
                    {"mean": "mean", "sum": "sum", "median": "median"}[agg.lower()]
                ).reset_index()
                agg_df_plot.columns = [cat_col, agg]
                y_axis = agg
            
            agg_df_plot = agg_df_plot.sort_values(y_axis, ascending=False).head(20)
            
            fig = px.bar(agg_df_plot, x=cat_col, y=y_axis,
                         color=y_axis, color_continuous_scale=["#1e1b4b", "#6366f1", "#a78bfa"])
            fig.update_layout(**PLOTLY_TEMPLATE, title=f"{agg} of {val_col} by {cat_col}",
                              height=380, margin=dict(l=0,r=0,t=40,b=0), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
