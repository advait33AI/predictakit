# 🔮 AutoPredict — No-Code Predictive Analytics & A/B Testing Engine

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Upload data. Pick a target. Get predictions.**  
> No ML expertise required.

AutoPredict is an end-to-end, no-code machine learning platform that makes predictive analytics and A/B testing accessible to everyone — from data analysts to product managers to researchers.

---

## ✨ Features

### 📊 Predictive Analytics (AutoML)
- **Auto-trains 10+ algorithms** — Logistic Regression, Random Forest, Gradient Boosting, XGBoost, Neural Network, SVM, and more
- **Auto-detects task type** — Classification or Regression, intelligently
- **Auto-preprocessing** — Missing value imputation, encoding, scaling — all handled
- **5-fold Cross-Validated Leaderboard** — Compare models fairly with variance info
- **SHAP Explanations** — Understand *why* each prediction was made
- **Interactive Prediction UI** — Input values and get instant predictions

### 🧪 A/B Testing Suite
| Feature | Description |
|--------|-------------|
| **Sample Size Calculator** | Know how many users you need before starting |
| **Frequentist Testing** | Proportion Z-test + Mann-Whitney U / Welch's t-test |
| **Bayesian Testing** | P(B > A) with posterior distributions and credible intervals |
| **Sequential Analysis** | Track significance day-by-day |
| **SRM Check** | Detect Sample Ratio Mismatch — invalid experiments caught automatically |
| **Effect Size** | Cohen's d with plain-English interpretation |

### 📈 Data Explorer
- Distribution plots with category breakdowns
- Correlation heatmap + ranked pair table
- Scatter plots with regression trendlines
- Category aggregation analysis

### 📋 Reports
- One-click JSON export of full ML session (leaderboard, metrics, features)
- CSV download of model leaderboard

---

## 🚀 Quick Start

```bash
# Clone the repo
git clone https://github.com/yourusername/autopredict.git
cd autopredict

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

---

## 🗂️ Project Structure

```
autopredict/
├── app.py                    # Main Streamlit app + navigation
├── requirements.txt
├── pages/
│   ├── predictive.py         # AutoML workflow page
│   ├── ab_testing.py         # Full A/B testing suite
│   ├── explorer.py           # Data visualization
│   └── reports.py            # Report export
└── utils/
    ├── automl_engine.py      # Core AutoML pipeline (AutoPredictor class)
    ├── ab_engine.py          # Statistical testing functions
    └── data_utils.py         # Data loading, profiling, sample datasets
```

---

## 🧪 Sample Datasets (Built-in)

| Dataset | Task | Rows | Target |
|---------|------|------|--------|
| 🏦 Customer Churn | Classification | 500 | `churn` (Yes/No) |
| 📈 Sales Revenue | Regression | 500 | `monthly_revenue` |
| 💊 Medical Risk | Classification | 500 | `high_risk` (Yes/No) |

---

## 🔬 How It Works

### AutoML Pipeline
```
Upload CSV
    ↓
Auto-detect task (Classification / Regression)
    ↓
Auto-preprocess (impute, encode, scale)
    ↓
5-fold CV on 10+ models → Ranked Leaderboard
    ↓
Retrain best model on full training data
    ↓
Evaluate on held-out test set
    ↓
SHAP explanations + Interactive predictions
```

### A/B Testing Flow
```
Define hypothesis (conversion rate / mean)
    ↓
Calculate required sample size (power analysis)
    ↓
Run experiment → Input results
    ↓
SRM Check → Frequentist OR Bayesian test
    ↓
Decision: Winner / No winner / Gather more data
```

---

## 📦 Tech Stack

| Component | Library |
|-----------|---------|
| UI Framework | Streamlit |
| ML Models | scikit-learn, XGBoost |
| Statistical Tests | SciPy |
| Explainability | SHAP |
| Visualization | Plotly |
| Data | Pandas, NumPy |

---

## 🤝 Contributing

Pull requests welcome! Areas for improvement:
- Time-series forecasting (ARIMA, Prophet)
- Multi-armed bandit testing
- Feature engineering UI
- Model persistence (save/load models)
- More export formats (PDF, HTML)

---

## 📄 License

MIT License — use freely, attribution appreciated.

---

*Built with ❤️ using Python + Streamlit*
