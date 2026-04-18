"""
A/B Testing page — Full statistical testing suite
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import sys
sys.path.insert(0, "..")

from utils.ab_engine import (
    run_proportion_test, run_means_test, run_bayesian_ab,
    check_srm, calculate_sample_size, sequential_test_results
)
from utils.data_utils import generate_ab_sample_data


PLOTLY_TEMPLATE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,15,26,0.8)",
    font=dict(color="#e2e8f0", family="Space Grotesk"),
    colorway=["#6366f1", "#34d399", "#fbbf24", "#60a5fa"],
    xaxis=dict(gridcolor="rgba(99,102,241,0.1)"),
    yaxis=dict(gridcolor="rgba(99,102,241,0.1)"),
)


def show_ab_testing():
    st.markdown("## 🧪 A/B Testing Suite")
    st.markdown("Frequentist + Bayesian testing with power analysis, SRM checks, and sequential testing.")

    tab_sample_size, tab_freq, tab_bayes, tab_sequential = st.tabs([
        "📐 Sample Size Calculator",
        "📊 Frequentist Test",
        "🎲 Bayesian Test",
        "📅 Sequential Analysis"
    ])

    # ---- SAMPLE SIZE CALCULATOR ----
    with tab_sample_size:
        st.markdown("### 📐 How Many Users Do I Need?")
        st.markdown("Calculate the minimum sample size before running your experiment.")
        
        col1, col2 = st.columns(2)
        with col1:
            baseline = st.slider("Current conversion rate (%)", 1.0, 50.0, 5.0, 0.5) / 100
            mde = st.slider("Minimum detectable effect (%)", 1.0, 50.0, 10.0, 1.0) / 100
        with col2:
            power = st.slider("Statistical power (%)", 70, 95, 80, 5) / 100
            alpha = st.slider("Significance level α", 0.01, 0.10, 0.05, 0.01)
        
        n = calculate_sample_size(baseline, mde, alpha, power)
        target_rate = baseline * (1 + mde)
        
        col_r1, col_r2, col_r3, col_r4 = st.columns(4)
        col_r1.metric("Required per group", f"{n:,}")
        col_r2.metric("Total users needed", f"{n*2:,}")
        col_r3.metric("Baseline rate", f"{baseline*100:.1f}%")
        col_r4.metric("Target rate (B)", f"{target_rate*100:.1f}%")
        
        # Duration estimator
        st.markdown("#### ⏱ Experiment Duration Estimator")
        daily_traffic = st.number_input("Daily traffic (total users)", min_value=100, value=1000, step=100)
        split = st.slider("Traffic split per variant (%)", 10, 50, 50) / 100
        
        daily_per_group = daily_traffic * split
        days_needed = int(np.ceil(n / daily_per_group))
        
        st.markdown(f"""
        <div class="insight-box">
        At <b style="color:#a78bfa">{daily_traffic:,} daily users</b> with a <b style="color:#a78bfa">{split*100:.0f}%</b> split per variant,<br>
        you need approximately <b style="color:#34d399; font-size:1.2rem">{days_needed} days</b> to reach significance.<br>
        <span style="color:#94a3b8">({n:,} users per group × 2 = {n*2:,} total)</span>
        </div>
        """, unsafe_allow_html=True)
        
        # Power curve
        mde_range = np.linspace(0.02, 0.50, 30)
        n_range = [calculate_sample_size(baseline, m, alpha, power) for m in mde_range]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mde_range * 100, y=n_range,
                                 mode="lines+markers", name="Sample size",
                                 line=dict(color="#6366f1", width=3),
                                 marker=dict(size=5)))
        fig.add_vline(x=mde * 100, line_dash="dot", line_color="#34d399",
                     annotation_text=f"Your MDE: {mde*100:.0f}%")
        fig.update_layout(**PLOTLY_TEMPLATE, title="Sample Size vs Detectable Effect Size",
                          xaxis_title="Minimum Detectable Effect (%)",
                          yaxis_title="Required Sample per Group", height=350,
                          margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

    # ---- FREQUENTIST TEST ----
    with tab_freq:
        st.markdown("### 📊 Statistical Significance Test")
        
        test_type = st.radio("Test Type", ["Conversion Rate (Proportion)", "Mean / Revenue (Continuous)"],
                              horizontal=True)
        
        st.markdown("#### Load Data")
        scenario = st.selectbox("Try a sample scenario",
                                ["Custom", "E-commerce Checkout", "Email Campaign", "Pricing Page"])
        
        if scenario != "Custom":
            sample = generate_ab_sample_data(scenario)
            st.info(f"📝 {sample['description']} | Metric: {sample['metric']}")
        
        alpha_f = st.slider("Significance Level α", 0.01, 0.10, 0.05, 0.01, key="freq_alpha")
        
        if test_type == "Conversion Rate (Proportion)":
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Variant A (Control)**")
                if scenario != "Custom":
                    vis_a = st.number_input("Visitors", value=sample["visitors_a"], key="vis_a")
                    conv_a = st.number_input("Conversions", value=sample["conversions_a"], key="conv_a")
                else:
                    vis_a = st.number_input("Visitors", value=1000, key="vis_a")
                    conv_a = st.number_input("Conversions", value=50, key="conv_a")
                st.metric("Conversion Rate", f"{conv_a/vis_a*100:.2f}%")
            
            with col_b:
                st.markdown("**Variant B (Treatment)**")
                if scenario != "Custom":
                    vis_b = st.number_input("Visitors", value=sample["visitors_b"], key="vis_b")
                    conv_b = st.number_input("Conversions", value=sample["conversions_b"], key="conv_b")
                else:
                    vis_b = st.number_input("Visitors", value=1000, key="vis_b")
                    conv_b = st.number_input("Conversions", value=60, key="conv_b")
                st.metric("Conversion Rate", f"{conv_b/vis_b*100:.2f}%")
            
            if st.button("Run Test 🧪", key="run_prop_test"):
                result = run_proportion_test(conv_a, vis_a, conv_b, vis_b, alpha_f)
                srm = check_srm(vis_a, vis_b)
                
                _show_prop_results(result, srm, vis_a, vis_b, conv_a, conv_b)
        
        else:  # Means test
            st.markdown("Paste comma-separated values for each group:")
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Variant A (Control)**")
                raw_a = st.text_area("Values A", "12.5, 8.3, 15.2, 9.8, 11.1, 13.4, 7.6, 10.2, 14.8, 9.1")
            with col_b:
                st.markdown("**Variant B (Treatment)**")
                raw_b = st.text_area("Values B", "14.2, 11.5, 16.8, 12.1, 13.9, 15.6, 10.3, 12.8, 17.1, 11.4")
            
            if st.button("Run Test 🧪", key="run_mean_test"):
                try:
                    data_a = np.array([float(x.strip()) for x in raw_a.split(",") if x.strip()])
                    data_b = np.array([float(x.strip()) for x in raw_b.split(",") if x.strip()])
                    result = run_means_test(data_a, data_b, alpha_f)
                    _show_means_results(result, data_a, data_b)
                except Exception as e:
                    st.error(f"Error parsing data: {e}")

    # ---- BAYESIAN TEST ----
    with tab_bayes:
        st.markdown("### 🎲 Bayesian A/B Test")
        st.markdown("Get the **probability that B beats A** — no arbitrary p-value thresholds.")
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Variant A (Control)**")
            b_vis_a = st.number_input("Visitors A", value=5200, key="b_vis_a")
            b_conv_a = st.number_input("Conversions A", value=468, key="b_conv_a")
        with col_b:
            st.markdown("**Variant B (Treatment)**")
            b_vis_b = st.number_input("Visitors B", value=5050, key="b_vis_b")
            b_conv_b = st.number_input("Conversions B", value=505, key="b_conv_b")
        
        if st.button("Run Bayesian Test 🎲"):
            result = run_bayesian_ab(b_conv_a, b_vis_a, b_conv_b, b_vis_b)
            _show_bayesian_results(result, b_conv_a, b_vis_a, b_conv_b, b_vis_b)

    # ---- SEQUENTIAL TESTING ----
    with tab_sequential:
        st.markdown("### 📅 Sequential Testing Timeline")
        st.markdown("See how significance evolved day by day throughout your experiment.")
        
        st.markdown("Using a simulated 14-day experiment:")
        
        np.random.seed(42)
        n_days = 14
        daily_v_a = np.random.randint(300, 500, n_days).tolist()
        daily_v_b = np.random.randint(290, 510, n_days).tolist()
        base_rate_a = 0.09
        base_rate_b = 0.10
        daily_c_a = [int(v * np.random.normal(base_rate_a, 0.015)) for v in daily_v_a]
        daily_c_b = [int(v * np.random.normal(base_rate_b, 0.015)) for v in daily_v_b]
        
        seq_df = sequential_test_results(daily_c_a, daily_v_a, daily_c_b, daily_v_b)
        
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=("Conversion Rates Over Time", "p-value Over Time"),
                            vertical_spacing=0.12)
        
        fig.add_trace(go.Scatter(x=seq_df["Day"], y=seq_df["Rate A"] * 100,
                                 name="Variant A", line=dict(color="#6366f1", width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=seq_df["Day"], y=seq_df["Rate B"] * 100,
                                 name="Variant B", line=dict(color="#34d399", width=2)), row=1, col=1)
        
        colors = ["#34d399" if sig else "#94a3b8" for sig in seq_df["Significant"]]
        fig.add_trace(go.Bar(x=seq_df["Day"], y=seq_df["p-value"],
                             name="p-value", marker_color=colors, opacity=0.8), row=2, col=1)
        fig.add_hline(y=0.05, line_dash="dot", line_color="#fbbf24",
                     annotation_text="α = 0.05", row=2, col=1)
        
        fig.update_layout(**PLOTLY_TEMPLATE, height=500, margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig, use_container_width=True)
        
        # Find first significant day
        sig_days = seq_df[seq_df["Significant"]]
        if not sig_days.empty:
            first_sig = sig_days.iloc[0]["Day"]
            st.markdown(f"""
            <div class="success-box">
            ✅ <b style="color:#34d399">First reached significance on Day {int(first_sig)}</b><br>
            <span style="color:#94a3b8">However, peeking and stopping early inflates false positive rates. 
            Always run experiments to their planned duration unless using proper sequential methods.</span>
            </div>
            """, unsafe_allow_html=True)


def _show_prop_results(result, srm, vis_a, vis_b, conv_a, conv_b):
    """Display proportion test results."""
    # SRM warning
    if srm["has_srm"]:
        st.markdown(f"""
        <div class="warning-box">
        ⚠️ <b>Sample Ratio Mismatch detected!</b><br>
        Expected 50/50 split but got {srm['actual_split']*100:.1f}%/{(1-srm['actual_split'])*100:.1f}% (p={srm['p_value']:.4f}). 
        Results may be invalid. Check your traffic allocation.
        </div>
        """, unsafe_allow_html=True)
    
    winner_color = "#34d399" if result["winner"] != "No winner" else "#fbbf24"
    winner_icon = "🏆" if result["winner"] != "No winner" else "⚖️"
    
    st.markdown(f"""
    <div class="{'success-box' if result['significant'] else 'warning-box'}">
    {winner_icon} <b style="color:{winner_color}; font-size:1.2rem">
    {'Statistically significant! Winner: ' + result['winner'] if result['significant'] else 'Not statistically significant yet'}
    </b>
    </div>
    """, unsafe_allow_html=True)
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rate A", f"{result['rate_a']*100:.2f}%")
    c2.metric("Rate B", f"{result['rate_b']*100:.2f}%", f"{result['lift_pct']:+.2f}% lift")
    c3.metric("p-value", f"{result['p_value']:.4f}", delta="< 0.05 ✅" if result["significant"] else "> 0.05 ❌")
    c4.metric("Chi² statistic", f"{result['chi2']:.3f}")
    
    # Visual comparison
    fig = go.Figure()
    for label, rate, ci, color in [
        ("A (Control)", result["rate_a"], result["ci_a"], "#6366f1"),
        ("B (Treatment)", result["rate_b"], result["ci_b"], "#34d399"),
    ]:
        fig.add_trace(go.Bar(
            x=[label], y=[rate * 100],
            error_y=dict(type="data", array=[(ci[1] - rate) * 100], arrayminus=[(rate - ci[0]) * 100]),
            marker_color=color, name=label, width=0.4,
        ))
    fig.add_annotation(x=0.5, y=max(result["rate_a"], result["rate_b"]) * 100 * 1.1,
                       text=f"Lift: {result['lift_pct']:+.2f}%", showarrow=False,
                       font=dict(color="#fbbf24", size=14))
    fig.update_layout(**PLOTLY_TEMPLATE, title="Conversion Rate Comparison (95% CI)",
                      yaxis_title="Conversion Rate (%)", height=350, margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig, use_container_width=True)


def _show_means_results(result, data_a, data_b):
    """Display means test results."""
    st.markdown(f"""
    <div class="{'success-box' if result['significant'] else 'warning-box'}">
    <b style="color:{'#34d399' if result['significant'] else '#fbbf24'}; font-size:1.1rem">
    {'✅ Significant! Winner: ' + result['winner'] if result['significant'] else '⚖️ Not yet significant'}
    </b> | {result['effect_emoji']} Effect Size: {result['effect_label']} (d={result['cohens_d']:.3f})
    </div>
    """, unsafe_allow_html=True)
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean A", f"{result['mean_a']:.3f}")
    c2.metric("Mean B", f"{result['mean_b']:.3f}", f"{result['lift_pct']:+.2f}% lift")
    c3.metric("p-value", f"{result['p_value']:.4f}")
    c4.metric("Test Used", result["test_type"].split("'")[0])
    
    # Distribution plot
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=data_a, name="A", opacity=0.7,
                               marker_color="#6366f1", nbinsx=20))
    fig.add_trace(go.Histogram(x=data_b, name="B", opacity=0.7,
                               marker_color="#34d399", nbinsx=20))
    fig.update_layout(**PLOTLY_TEMPLATE, barmode="overlay", title="Distribution Comparison",
                      xaxis_title="Value", yaxis_title="Count", height=350,
                      margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig, use_container_width=True)


def _show_bayesian_results(result, conv_a, vis_a, conv_b, vis_b):
    """Display Bayesian test results."""
    winner = result["winner"]
    prob = result["prob_b_better"]
    
    color = "#34d399" if winner == "B" else ("#6366f1" if winner == "A" else "#fbbf24")
    
    st.markdown(f"""
    <div class="{'success-box' if winner != 'Inconclusive' else 'warning-box'}">
    <b style="color:{color}; font-size:1.2rem">
    {'🏆 Winner: ' + winner if winner != 'Inconclusive' else '⚖️ Inconclusive — gather more data'}
    </b><br>
    <span style="color:#94a3b8">Probability B beats A: <b style="color:#a78bfa">{prob*100:.1f}%</b> | 
    Expected Lift: <b style="color:#34d399">{result['expected_lift_pct']:+.1f}%</b> |
    95% Credible Interval: [{result['credible_interval_95'][0]*100:.2f}%, {result['credible_interval_95'][1]*100:.2f}%]</b>
    </span>
    </div>
    """, unsafe_allow_html=True)
    
    # Posterior distributions
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=result["samples_a"] * 100, name="Posterior A",
                               opacity=0.7, marker_color="#6366f1", nbinsx=50))
    fig.add_trace(go.Histogram(x=result["samples_b"] * 100, name="Posterior B",
                               opacity=0.7, marker_color="#34d399", nbinsx=50))
    fig.update_layout(**PLOTLY_TEMPLATE, barmode="overlay",
                      title=f"Posterior Distributions | P(B > A) = {prob*100:.1f}%",
                      xaxis_title="Conversion Rate (%)", height=380,
                      margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig, use_container_width=True)
    
    # Probability gauge
    fig2 = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        title={"text": "P(B beats A)", "font": {"color": "#e2e8f0"}},
        number={"suffix": "%", "font": {"color": "#a78bfa", "size": 40}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
            "bar": {"color": "#6366f1"},
            "steps": [
                {"range": [0, 50], "color": "rgba(99,102,241,0.1)"},
                {"range": [50, 95], "color": "rgba(99,102,241,0.2)"},
                {"range": [95, 100], "color": "rgba(52,211,153,0.3)"},
            ],
            "threshold": {"line": {"color": "#34d399", "width": 4}, "value": 95},
            "bgcolor": "rgba(15,15,26,0.8)",
        }
    ))
    fig2.update_layout(**PLOTLY_TEMPLATE, height=300, margin=dict(l=20,r=20,t=20,b=20))
    st.plotly_chart(fig2, use_container_width=True)
