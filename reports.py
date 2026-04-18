"""
Reports page — Generate and download analysis reports
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
from datetime import datetime


def show_reports():
    st.markdown("## 📋 Reports")
    st.markdown("Generate shareable analysis reports from your sessions.")

    if "predictor" not in st.session_state and "df" not in st.session_state:
        st.info("Run a Predictive Analytics or A/B test session first, then come here to export a report.")
        return

    st.markdown("### 📄 Export Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="background:rgba(15,15,26,0.8); border:1px solid rgba(99,102,241,0.2); border-radius:12px; padding:1.5rem;">
        <h4 style="color:#a78bfa; margin-top:0">📊 ML Analysis Report</h4>
        <p style="color:#94a3b8; font-size:0.9rem">Includes model leaderboard, metrics, feature importance, and insights.</p>
        </div>
        """, unsafe_allow_html=True)
        
        if "predictor" in st.session_state:
            predictor = st.session_state["predictor"]
            
            if st.button("📥 Download JSON Report"):
                report = _generate_ml_report(predictor)
                st.download_button(
                    "💾 Save Report",
                    data=json.dumps(report, indent=2, default=str),
                    file_name=f"autopredict_report_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    mime="application/json"
                )
            
            if st.button("📥 Download CSV Leaderboard"):
                lb_df = predictor.get_leaderboard_df()
                st.download_button(
                    "💾 Save Leaderboard CSV",
                    data=lb_df.to_csv(index=False),
                    file_name="model_leaderboard.csv",
                    mime="text/csv"
                )
        else:
            st.warning("No ML model trained yet. Go to 📊 Predictive Analytics first.")
    
    with col2:
        st.markdown("""
        <div style="background:rgba(15,15,26,0.8); border:1px solid rgba(99,102,241,0.2); border-radius:12px; padding:1.5rem;">
        <h4 style="color:#60a5fa; margin-top:0">🧪 A/B Test Summary</h4>
        <p style="color:#94a3b8; font-size:0.9rem">Statistical results, confidence intervals, and decision recommendation.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.info("Run an A/B test in the 🧪 tab to generate an A/B test report.")
    
    # Show current session summary
    if "predictor" in st.session_state:
        predictor = st.session_state["predictor"]
        st.markdown("---")
        st.markdown("### 📊 Current Session Summary")
        
        metrics = predictor.evaluate()
        lb = predictor.get_leaderboard_df()
        
        st.markdown(f"""
        | Field | Value |
        |-------|-------|
        | Task Type | {predictor.task_type.capitalize()} |
        | Target Column | `{predictor.target_column}` |
        | Best Model | **{predictor.best_model_name}** |
        | Models Evaluated | {len(lb)} |
        | Features Used | {len(predictor.feature_columns)} |
        """)
        
        metric_display = {k: v for k, v in metrics.items() if k not in ("Confusion Matrix", "Classification Report")}
        if metric_display:
            st.markdown("**Test Set Metrics:**")
            cols = st.columns(len(metric_display))
            for i, (k, v) in enumerate(metric_display.items()):
                cols[i].metric(k, v)


def _generate_ml_report(predictor) -> dict:
    """Generate a JSON report from the predictor session."""
    metrics = predictor.evaluate()
    lb = predictor.get_leaderboard_df()
    fi = predictor.get_feature_importance()
    
    clean_metrics = {k: v for k, v in metrics.items() if k not in ("Confusion Matrix", "Classification Report")}
    
    return {
        "generated_at": datetime.now().isoformat(),
        "tool": "AutoPredict v1.0",
        "session": {
            "task_type": predictor.task_type,
            "target_column": predictor.target_column,
            "feature_columns": predictor.feature_columns,
            "best_model": predictor.best_model_name,
        },
        "leaderboard": lb.to_dict(orient="records"),
        "test_metrics": clean_metrics,
        "top_features": fi.head(10).to_dict(orient="records") if not fi.empty else [],
    }
