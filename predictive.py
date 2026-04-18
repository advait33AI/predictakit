"""
Predictive Analytics page — Full AutoML workflow
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sys
sys.path.insert(0, "..")

from utils.data_utils import load_data, validate_data, profile_data, get_sample_datasets
from utils.automl_engine import AutoPredictor


DARK_COLORS = {
    "bg": "#0f0f1a",
    "primary": "#6366f1",
    "secondary": "#a78bfa",
    "accent": "#34d399",
    "warn": "#fbbf24",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
}

PLOTLY_TEMPLATE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,15,26,0.8)",
    font=dict(color="#e2e8f0", family="Space Grotesk"),
    colorway=["#6366f1", "#34d399", "#fbbf24", "#60a5fa", "#f472b6", "#fb923c"],
    xaxis=dict(gridcolor="rgba(99,102,241,0.1)", showgrid=True),
    yaxis=dict(gridcolor="rgba(99,102,241,0.1)", showgrid=True),
)


def show_predictive():
    st.markdown("## 📊 Predictive Analytics")
    st.markdown("Upload data, pick a target, and let AutoPredict train & evaluate 10+ models automatically.")
    
    # --- Data Source ---
    st.markdown("### 1️⃣ Load Your Data")
    
    tab_upload, tab_sample = st.tabs(["📁 Upload CSV/Excel", "🎲 Use Sample Dataset"])
    
    df = None
    with tab_upload:
        uploaded = st.file_uploader("Drop your file here", type=["csv", "xlsx", "xls"])
        if uploaded:
            df = load_data(uploaded)
            if df is not None:
                st.session_state["df"] = df
                st.success(f"✅ Loaded {len(df):,} rows × {len(df.columns)} columns")

    with tab_sample:
        samples = get_sample_datasets()
        sample_choice = st.selectbox("Choose a sample dataset", list(samples.keys()))
        if st.button("Load Sample Dataset"):
            sample_info = samples[sample_choice]
            st.session_state["df"] = sample_info["df"]
            st.session_state["suggested_target"] = sample_info["target"]
            st.session_state["sample_desc"] = sample_info["description"]
            st.success(f"✅ Sample loaded: {sample_info['description']}")

    # Use cached df
    if "df" in st.session_state:
        df = st.session_state["df"]
    
    if df is None:
        st.info("👆 Upload a dataset or choose a sample to get started.")
        return

    # --- Data Preview ---
    with st.expander("🔍 Data Preview", expanded=False):
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", f"{len(df):,}")
        col2.metric("Columns", len(df.columns))
        col3.metric("Missing Values", f"{df.isnull().sum().sum():,}")
        st.dataframe(df.head(20), use_container_width=True)

    # Validation warnings
    is_valid, issues = validate_data(df)
    if issues:
        for issue in issues:
            st.markdown(f'<div class="warning-box">{issue}</div>', unsafe_allow_html=True)

    st.markdown("---")
    
    # --- Target Selection ---
    st.markdown("### 2️⃣ Configure")
    
    col_cfg1, col_cfg2 = st.columns([2, 1])
    with col_cfg1:
        default_target = st.session_state.get("suggested_target", df.columns[-1])
        target_idx = list(df.columns).index(default_target) if default_target in df.columns else 0
        target = st.selectbox("🎯 Select Target Column (what to predict)", df.columns, index=target_idx)
    
    with col_cfg2:
        alpha = st.slider("Significance Level (α)", 0.01, 0.20, 0.05, 0.01)

    feature_cols = [c for c in df.columns if c != target]
    st.multiselect("🔧 Features to use (all by default)", feature_cols,
                   default=feature_cols, key="selected_features")
    
    selected_features = st.session_state.get("selected_features", feature_cols)
    if not selected_features:
        st.warning("Please select at least one feature.")
        return

    df_model = df[selected_features + [target]].dropna(subset=[target])

    st.markdown("---")

    # --- Train ---
    st.markdown("### 3️⃣ Run AutoML")
    
    if st.button("🚀 Train All Models", type="primary"):
        predictor = AutoPredictor()
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def update_progress(pct, msg):
            progress_bar.progress(pct)
            status_text.markdown(f"<span style='color:#a78bfa'>{msg}</span>", unsafe_allow_html=True)
        
        with st.spinner("Training models..."):
            predictor.fit(df_model, target, progress_callback=update_progress)
        
        st.session_state["predictor"] = predictor
        st.session_state["target"] = target
        progress_bar.empty()
        status_text.empty()
        st.success(f"🏆 Best model: **{predictor.best_model_name}** | Task: **{predictor.task_type.capitalize()}**")

    # --- Results ---
    if "predictor" in st.session_state:
        predictor = st.session_state["predictor"]
        
        st.markdown("---")
        st.markdown("### 4️⃣ Results")
        
        tab_lb, tab_eval, tab_fi, tab_predict = st.tabs([
            "🏆 Leaderboard", "📊 Evaluation", "💡 Feature Importance", "🔮 Make Predictions"
        ])
        
        with tab_lb:
            st.markdown("#### Model Leaderboard (Cross-Validated)")
            lb_df = predictor.get_leaderboard_df()
            
            # Highlight best
            metric_col = [c for c in lb_df.columns if "AUC" in c or "R²" in c][0]
            
            fig = px.bar(
                lb_df, x=metric_col, y="Model", orientation="h",
                color=metric_col, color_continuous_scale=["#1e1b4b", "#6366f1", "#a78bfa"],
                title="Model Performance Comparison"
            )
            fig.update_layout(**PLOTLY_TEMPLATE, title_font_size=16, showlegend=False,
                              height=400, margin=dict(l=0, r=0, t=40, b=0))
            fig.add_vline(x=lb_df[metric_col].max(), line_dash="dot",
                         line_color="#34d399", annotation_text="Best")
            st.plotly_chart(fig, use_container_width=True)
            
            # Table
            lb_display = lb_df.copy()
            lb_display.insert(0, "Rank", range(1, len(lb_display)+1))
            lb_display.iloc[0, 0] = "🏆 1"
            st.dataframe(lb_display.set_index("Rank"), use_container_width=True)
        
        with tab_eval:
            st.markdown("#### Test Set Evaluation")
            metrics = predictor.evaluate()
            
            metric_keys = [k for k in metrics if k not in ("Confusion Matrix", "Classification Report")]
            cols = st.columns(len(metric_keys))
            for i, k in enumerate(metric_keys):
                cols[i].metric(k, metrics[k])
            
            if predictor.task_type == "classification":
                cm = np.array(metrics.get("Confusion Matrix", []))
                if cm.size > 0:
                    st.markdown("**Confusion Matrix**")
                    labels = [str(c) for c in predictor.label_encoder.classes_] if predictor.label_encoder else None
                    fig_cm = px.imshow(
                        cm, text_auto=True, aspect="auto",
                        labels=dict(x="Predicted", y="Actual"),
                        x=labels, y=labels,
                        color_continuous_scale=["#0f0f1a", "#6366f1"],
                    )
                    fig_cm.update_layout(**PLOTLY_TEMPLATE, height=350, margin=dict(l=0, r=0, t=20, b=0))
                    st.plotly_chart(fig_cm, use_container_width=True)
            else:
                # Actual vs Predicted
                y_pred = predictor.trained_pipeline.predict(predictor.X_test)
                fig_ap = go.Figure()
                fig_ap.add_trace(go.Scatter(
                    x=predictor.y_test, y=y_pred,
                    mode="markers", marker=dict(color="#6366f1", opacity=0.6, size=5),
                    name="Predictions"
                ))
                min_val = min(predictor.y_test.min(), y_pred.min())
                max_val = max(predictor.y_test.max(), y_pred.max())
                fig_ap.add_trace(go.Scatter(
                    x=[min_val, max_val], y=[min_val, max_val],
                    mode="lines", line=dict(color="#34d399", dash="dot"), name="Perfect Fit"
                ))
                fig_ap.update_layout(**PLOTLY_TEMPLATE, title="Actual vs Predicted",
                                     xaxis_title="Actual", yaxis_title="Predicted", height=400)
                st.plotly_chart(fig_ap, use_container_width=True)
        
        with tab_fi:
            st.markdown("#### Feature Importance")
            fi_df = predictor.get_feature_importance()
            
            if not fi_df.empty:
                fig_fi = px.bar(
                    fi_df.head(15), x="Importance", y="Feature", orientation="h",
                    color="Importance", color_continuous_scale=["#1e1b4b", "#6366f1", "#34d399"],
                    title="Top 15 Most Influential Features"
                )
                fig_fi.update_layout(**PLOTLY_TEMPLATE, showlegend=False, height=450,
                                     margin=dict(l=0, r=0, t=40, b=0))
                st.plotly_chart(fig_fi, use_container_width=True)
                
                st.markdown("""
                <div class="insight-box">
                <b style="color:#a78bfa">💡 How to read this:</b><br>
                <span style="color:#94a3b8">Features with higher importance have more influence on predictions. 
                Focus on these variables for business interventions.</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("Feature importance not available for this model type.")
        
        with tab_predict:
            st.markdown("#### 🔮 Make Predictions on New Data")
            st.markdown("Enter values below and get an instant prediction.")
            
            input_vals = {}
            num_cols = predictor.feature_columns
            col_pairs = [num_cols[i:i+3] for i in range(0, len(num_cols), 3)]
            
            for row in col_pairs:
                cols = st.columns(len(row))
                for j, feat in enumerate(row):
                    if df[feat].dtype in [np.float64, np.int64]:
                        val = cols[j].number_input(feat, value=float(df[feat].median()), key=f"pred_{feat}")
                    else:
                        options = df[feat].dropna().unique().tolist()
                        val = cols[j].selectbox(feat, options, key=f"pred_{feat}")
                    input_vals[feat] = val
            
            if st.button("🔮 Predict"):
                input_df = pd.DataFrame([input_vals])
                prediction = predictor.predict(input_df)[0]
                proba = predictor.predict_proba(input_df)
                
                st.markdown(f"""
                <div class="success-box">
                <b style="color:#34d399; font-size:1.2rem">Prediction: {prediction}</b><br>
                </div>
                """, unsafe_allow_html=True)
                
                if proba is not None and predictor.label_encoder is not None:
                    classes = predictor.label_encoder.classes_
                    proba_df = pd.DataFrame({
                        "Class": classes,
                        "Probability": proba[0]
                    }).sort_values("Probability", ascending=False)
                    
                    fig_prob = px.bar(proba_df, x="Class", y="Probability",
                                     color="Probability", color_continuous_scale=["#1e1b4b", "#6366f1"])
                    fig_prob.update_layout(**PLOTLY_TEMPLATE, showlegend=False, height=250,
                                          yaxis_range=[0, 1], margin=dict(l=0,r=0,t=10,b=0))
                    st.plotly_chart(fig_prob, use_container_width=True)
