"""
AutoPredict - No-Code Predictive Analytics Engine
Main application entry point
"""

import streamlit as st

st.set_page_config(
    page_title="AutoPredict",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a polished look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a3e 50%, #0d1b2a 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        border: 1px solid rgba(99, 102, 241, 0.3);
        margin-bottom: 2rem;
        text-align: center;
    }
    
    .main-header h1 {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -1px;
    }
    
    .main-header p {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    
    .feature-card {
        background: rgba(15, 15, 26, 0.8);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        border-color: rgba(99, 102, 241, 0.6);
        box-shadow: 0 0 20px rgba(99, 102, 241, 0.1);
    }
    
    .metric-pill {
        display: inline-block;
        background: rgba(99, 102, 241, 0.15);
        color: #a78bfa;
        padding: 0.2rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.2rem;
        font-family: 'JetBrains Mono', monospace;
    }
    
    div[data-testid="stSidebar"] {
        background: #0a0a14;
        border-right: 1px solid rgba(99, 102, 241, 0.2);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        letter-spacing: 0.3px;
        transition: all 0.3s;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4);
    }
    
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(15, 15, 26, 0.5);
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94a3b8;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background: rgba(99, 102, 241, 0.3) !important;
        color: #a78bfa !important;
    }
    
    .insight-box {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.1), rgba(139, 92, 246, 0.05));
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-left: 4px solid #6366f1;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
    }
    
    .warning-box {
        background: rgba(251, 191, 36, 0.08);
        border: 1px solid rgba(251, 191, 36, 0.3);
        border-left: 4px solid #fbbf24;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
    }
    
    .success-box {
        background: rgba(52, 211, 153, 0.08);
        border: 1px solid rgba(52, 211, 153, 0.3);
        border-left: 4px solid #34d399;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
    }
    
    .code-mono {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
    }
    
    hr {
        border-color: rgba(99, 102, 241, 0.15);
    }
</style>
""", unsafe_allow_html=True)


def main():
    # Sidebar navigation
    with st.sidebar:
        st.markdown("## 🔮 AutoPredict")
        st.markdown("---")
        
        page = st.radio(
            "Navigate",
            ["🏠 Home", "📊 Predictive Analytics", "🧪 A/B Testing", "📈 Data Explorer", "📋 Reports"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        st.markdown("""
        <div style='color: #475569; font-size: 0.8rem; line-height: 1.6;'>
        <b style='color: #6366f1;'>AutoPredict v1.0</b><br>
        No-code ML for everyone.<br><br>
        Upload → Analyze → Predict<br>
        in minutes, not months.
        </div>
        """, unsafe_allow_html=True)

    # Route to pages
    if page == "🏠 Home":
        show_home()
    elif page == "📊 Predictive Analytics":
        from pages.predictive import show_predictive
        show_predictive()
    elif page == "🧪 A/B Testing":
        from pages.ab_testing import show_ab_testing
        show_ab_testing()
    elif page == "📈 Data Explorer":
        from pages.explorer import show_explorer
        show_explorer()
    elif page == "📋 Reports":
        from pages.reports import show_reports
        show_reports()


def show_home():
    st.markdown("""
    <div class="main-header">
        <h1>🔮 AutoPredict</h1>
        <p>No-code Predictive Analytics & A/B Testing — Upload data. Get insights. Make decisions.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:2rem">🤖</div>
            <h4 style="color:#a78bfa; margin:0.5rem 0">AutoML</h4>
            <p style="color:#94a3b8; font-size:0.9rem; margin:0">Auto-selects the best model from 10+ algorithms</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:2rem">🧪</div>
            <h4 style="color:#60a5fa; margin:0.5rem 0">A/B Testing</h4>
            <p style="color:#94a3b8; font-size:0.9rem; margin:0">Statistical significance testing with power analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:2rem">💡</div>
            <h4 style="color:#34d399; margin:0.5rem 0">Explainable AI</h4>
            <p style="color:#94a3b8; font-size:0.9rem; margin:0">SHAP values explain every prediction clearly</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:2rem">📋</div>
            <h4 style="color:#fb923c; margin:0.5rem 0">Auto Reports</h4>
            <p style="color:#94a3b8; font-size:0.9rem; margin:0">One-click PDF/HTML reports for stakeholders</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.subheader("🚀 Quick Start")
        st.markdown("""
        1. **Upload** your CSV data file
        2. **Select** the target column to predict  
        3. **Run AutoML** — models train automatically
        4. **Explore** SHAP explanations & predictions
        5. **Export** a ready-to-share report
        """)
        
        st.markdown("""
        <div class="insight-box">
        <b style="color:#a78bfa">No ML expertise needed.</b><br>
        <span style="color:#94a3b8">AutoPredict handles preprocessing, feature engineering, model selection, hyperparameter tuning, and evaluation automatically.</span>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("▶  Try with Sample Data"):
            st.session_state["use_sample"] = True
            st.info("Sample data loaded! Go to 📊 Predictive Analytics to explore.")
    
    with col_right:
        st.subheader("📦 Supported Use Cases")
        
        cases = [
            ("🏦", "Customer Churn Prediction", "Classification"),
            ("🏷️", "Sales Forecasting", "Regression / Time-Series"),
            ("💊", "Medical Risk Scoring", "Classification"),
            ("🛒", "Demand Forecasting", "Regression"),
            ("📧", "Spam / Fraud Detection", "Classification"),
            ("📣", "Marketing A/B Tests", "Hypothesis Testing"),
        ]
        
        for icon, name, mtype in cases:
            st.markdown(f"""
            <div style="display:flex; align-items:center; gap:0.8rem; padding:0.6rem 0; border-bottom:1px solid rgba(99,102,241,0.1)">
                <span style="font-size:1.3rem">{icon}</span>
                <div>
                    <span style="color:#e2e8f0; font-weight:500">{name}</span>
                    <span class="metric-pill">{mtype}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
