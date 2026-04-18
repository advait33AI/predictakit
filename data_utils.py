"""
Data utilities: loading, validation, profiling, sample data generation
"""

import pandas as pd
import numpy as np
import io
import streamlit as st
from typing import Optional, Tuple


def load_data(uploaded_file) -> Optional[pd.DataFrame]:
    """Load CSV/Excel file from Streamlit uploader."""
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Unsupported file type. Please upload CSV or Excel.")
            return None
        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None


def validate_data(df: pd.DataFrame) -> Tuple[bool, list]:
    """Validate dataframe for ML readiness."""
    issues = []
    
    if len(df) < 50:
        issues.append("⚠️ Dataset has fewer than 50 rows — results may be unreliable.")
    
    if df.isnull().sum().sum() / df.size > 0.3:
        issues.append("⚠️ More than 30% of values are missing — consider cleaning your data.")
    
    near_constant = [c for c in df.columns if df[c].nunique() <= 1]
    if near_constant:
        issues.append(f"⚠️ Constant columns (will be dropped): {', '.join(near_constant)}")
    
    high_cardinality = [c for c in df.select_dtypes("object").columns if df[c].nunique() > 50]
    if high_cardinality:
        issues.append(f"⚠️ High-cardinality text columns (may be noisy): {', '.join(high_cardinality)}")
    
    return len(issues) == 0, issues


def profile_data(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a data profile summary."""
    rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_missing = df[col].isnull().sum()
        pct_missing = round(n_missing / len(df) * 100, 1)
        n_unique = df[col].nunique()
        
        if df[col].dtype in [np.float64, np.int64]:
            stats = {
                "Column": col,
                "Type": dtype,
                "Missing %": pct_missing,
                "Unique": n_unique,
                "Mean": round(df[col].mean(), 3),
                "Std": round(df[col].std(), 3),
                "Min": df[col].min(),
                "Max": df[col].max(),
            }
        else:
            top_val = df[col].value_counts().index[0] if n_unique > 0 else "N/A"
            stats = {
                "Column": col,
                "Type": dtype,
                "Missing %": pct_missing,
                "Unique": n_unique,
                "Mean": "—",
                "Std": "—",
                "Min": "—",
                "Max": str(top_val)[:30],
            }
        rows.append(stats)
    return pd.DataFrame(rows)


def get_sample_datasets() -> dict:
    """Generate realistic sample datasets for demo purposes."""
    np.random.seed(42)
    n = 500

    # Churn dataset
    churn_df = pd.DataFrame({
        "tenure_months": np.random.randint(1, 72, n),
        "monthly_charges": np.random.uniform(18, 120, n),
        "total_charges": np.random.uniform(20, 8000, n),
        "contract_type": np.random.choice(["Month-to-month", "One year", "Two year"], n),
        "internet_service": np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.2]),
        "tech_support": np.random.choice(["Yes", "No"], n, p=[0.4, 0.6]),
        "num_support_tickets": np.random.poisson(1.5, n),
        "age_group": np.random.choice(["18-25", "26-35", "36-50", "50+"], n),
        "payment_method": np.random.choice(["Credit card", "Bank transfer", "Electronic check", "Mailed check"], n),
    })
    
    # Create realistic churn probability
    churn_score = (
        -0.05 * churn_df["tenure_months"]
        + 0.02 * churn_df["monthly_charges"]
        + 0.5 * (churn_df["contract_type"] == "Month-to-month").astype(int)
        + 0.3 * (churn_df["internet_service"] == "Fiber optic").astype(int)
        + 0.2 * churn_df["num_support_tickets"]
        + np.random.normal(0, 0.5, n)
    )
    churn_df["churn"] = (churn_score > churn_score.median()).map({True: "Yes", False: "No"})

    # Sales forecasting dataset
    sales_df = pd.DataFrame({
        "region": np.random.choice(["North", "South", "East", "West"], n),
        "product_category": np.random.choice(["Electronics", "Clothing", "Food", "Sports"], n),
        "advertising_spend": np.random.uniform(500, 10000, n),
        "store_size_sqft": np.random.randint(500, 5000, n),
        "num_employees": np.random.randint(5, 50, n),
        "competitor_stores_nearby": np.random.randint(0, 5, n),
        "avg_customer_rating": np.random.uniform(3.0, 5.0, n),
        "promotions_run": np.random.randint(0, 10, n),
        "foot_traffic_k": np.random.uniform(1, 20, n),
        "months_open": np.random.randint(1, 120, n),
    })
    sales_df["monthly_revenue"] = (
        800
        + 0.4 * sales_df["advertising_spend"]
        + 2 * sales_df["store_size_sqft"]
        + 100 * sales_df["num_employees"]
        - 200 * sales_df["competitor_stores_nearby"]
        + 500 * sales_df["avg_customer_rating"]
        + 150 * sales_df["promotions_run"]
        + 300 * sales_df["foot_traffic_k"]
        + np.random.normal(0, 2000, n)
    ).clip(1000, 200000)

    # Medical risk dataset
    medical_df = pd.DataFrame({
        "age": np.random.randint(20, 80, n),
        "bmi": np.random.normal(27, 5, n).clip(16, 50),
        "blood_pressure": np.random.randint(70, 180, n),
        "cholesterol": np.random.randint(150, 300, n),
        "glucose": np.random.randint(80, 200, n),
        "smoking": np.random.choice(["Yes", "No"], n, p=[0.25, 0.75]),
        "exercise_freq": np.random.choice(["Never", "Rarely", "Sometimes", "Daily"], n),
        "family_history": np.random.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        "stress_level": np.random.choice(["Low", "Medium", "High"], n),
        "sleep_hours": np.random.uniform(4, 10, n),
    })
    risk_score = (
        0.03 * medical_df["age"]
        + 0.1 * medical_df["bmi"]
        + 0.02 * medical_df["blood_pressure"]
        + 0.01 * medical_df["glucose"]
        + 0.5 * (medical_df["smoking"] == "Yes").astype(int)
        + 0.4 * (medical_df["family_history"] == "Yes").astype(int)
        + np.random.normal(0, 0.5, n)
    )
    medical_df["high_risk"] = (risk_score > risk_score.quantile(0.6)).map({True: "Yes", False: "No"})

    return {
        "🏦 Customer Churn": {"df": churn_df, "target": "churn", "description": "Predict whether a customer will churn"},
        "📈 Sales Revenue": {"df": sales_df, "target": "monthly_revenue", "description": "Forecast monthly store revenue"},
        "💊 Medical Risk": {"df": medical_df, "target": "high_risk", "description": "Predict high-risk patients"},
    }


def generate_ab_sample_data(scenario: str) -> dict:
    """Generate sample A/B test data."""
    np.random.seed(42)
    
    if scenario == "E-commerce Checkout":
        return {
            "visitors_a": 5200, "conversions_a": 468,
            "visitors_b": 5050, "conversions_b": 505,
            "description": "Testing a simplified checkout flow (B) vs original (A)",
            "metric": "Conversion Rate",
        }
    elif scenario == "Email Campaign":
        return {
            "visitors_a": 12000, "conversions_a": 840,
            "visitors_b": 11800, "conversions_b": 1003,
            "description": "Testing personalized subject lines (B) vs generic (A)",
            "metric": "Open Rate",
        }
    elif scenario == "Pricing Page":
        return {
            "visitors_a": 3100, "conversions_a": 93,
            "visitors_b": 3050, "conversions_b": 110,
            "description": "Testing highlighted recommended plan (B) vs flat layout (A)",
            "metric": "Plan Signup Rate",
        }
    else:
        return {
            "visitors_a": 4000, "conversions_a": 300,
            "visitors_b": 3950, "conversions_b": 340,
            "description": "Generic A/B test scenario",
            "metric": "Conversion Rate",
        }
