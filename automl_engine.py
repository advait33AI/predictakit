"""
AutoML Engine — Handles end-to-end ML pipeline:
preprocessing, feature engineering, model selection, training, evaluation
"""

import pandas as pd
import numpy as np
import warnings
from typing import Optional
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Models
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                               GradientBoostingClassifier, GradientBoostingRegressor,
                               ExtraTreesClassifier, ExtraTreesRegressor)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor

# Metrics
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              r2_score, mean_squared_error, mean_absolute_error,
                              confusion_matrix, classification_report)

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


CLASSIFICATION_MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(probability=True, random_state=42),
    "Neural Network": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42),
}

REGRESSION_MODELS = {
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.01, max_iter=10000),
    "Elastic Net": ElasticNet(max_iter=10000),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    "Extra Trees": ExtraTreesRegressor(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
    "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=5),
    "SVR": SVR(kernel="rbf"),
    "Neural Network": MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42),
}

if HAS_XGB:
    CLASSIFICATION_MODELS["XGBoost"] = XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss", verbosity=0)
    REGRESSION_MODELS["XGBoost"] = XGBRegressor(n_estimators=100, random_state=42, verbosity=0)


class AutoPredictor:
    """
    End-to-end AutoML pipeline for classification and regression.
    """

    def __init__(self):
        self.task_type = None
        self.target_column = None
        self.feature_columns = None
        self.preprocessor = None
        self.best_model = None
        self.best_model_name = None
        self.leaderboard = []
        self.label_encoder = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.trained_pipeline = None
        self.shap_explainer = None
        self.shap_values = None

    def detect_task(self, df: pd.DataFrame, target: str) -> str:
        """Detect whether this is classification or regression."""
        col = df[target].dropna()
        n_unique = col.nunique()
        if col.dtype == "object" or col.dtype.name == "category":
            return "classification"
        if n_unique <= 15 and n_unique / len(col) < 0.05:
            return "classification"
        return "regression"

    def get_feature_types(self, df: pd.DataFrame, features: list):
        """Separate numeric and categorical features."""
        num_features = df[features].select_dtypes(include=["int64", "float64"]).columns.tolist()
        cat_features = df[features].select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        return num_features, cat_features

    def build_preprocessor(self, num_features, cat_features):
        """Build sklearn ColumnTransformer for preprocessing."""
        transformers = []
        if num_features:
            num_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ])
            transformers.append(("num", num_pipeline, num_features))
        if cat_features:
            cat_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ])
            transformers.append(("cat", cat_pipeline, cat_features))
        return ColumnTransformer(transformers=transformers, remainder="drop")

    def fit(self, df: pd.DataFrame, target: str, progress_callback=None):
        """
        Full AutoML pipeline:
        1. Detect task
        2. Preprocess
        3. Train & evaluate all models
        4. Select best model
        5. Compute SHAP values
        """
        self.target_column = target
        self.feature_columns = [c for c in df.columns if c != target]

        # Task detection
        self.task_type = self.detect_task(df, target)

        # Prepare X, y
        X = df[self.feature_columns].copy()
        y = df[target].copy()

        # Encode target for classification
        if self.task_type == "classification":
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y.astype(str))

        # Train/test split
        stratify = y if self.task_type == "classification" else None
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify
        )

        # Preprocessor
        num_features, cat_features = self.get_feature_types(X, self.feature_columns)
        self.preprocessor = self.build_preprocessor(num_features, cat_features)

        # Model selection
        models = CLASSIFICATION_MODELS if self.task_type == "classification" else REGRESSION_MODELS
        self.leaderboard = []

        for i, (name, model) in enumerate(models.items()):
            if progress_callback:
                progress_callback(i / len(models), f"Training {name}...")
            try:
                pipe = Pipeline([
                    ("preprocessor", self.preprocessor),
                    ("model", model),
                ])
                if self.task_type == "classification":
                    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                    scores = cross_val_score(pipe, self.X_train, self.y_train,
                                            cv=cv, scoring="roc_auc_ovr_weighted", n_jobs=-1)
                    metric_name = "ROC-AUC (CV)"
                else:
                    cv = KFold(n_splits=5, shuffle=True, random_state=42)
                    scores = cross_val_score(pipe, self.X_train, self.y_train,
                                            cv=cv, scoring="r2", n_jobs=-1)
                    metric_name = "R² (CV)"

                self.leaderboard.append({
                    "Model": name,
                    metric_name: round(scores.mean(), 4),
                    "Std": round(scores.std(), 4),
                    "Status": "✅"
                })
            except Exception as e:
                self.leaderboard.append({
                    "Model": name,
                    metric_name: 0.0,
                    "Std": 0.0,
                    "Status": f"❌ {str(e)[:30]}"
                })

        # Sort leaderboard
        metric_col = "ROC-AUC (CV)" if self.task_type == "classification" else "R² (CV)"
        self.leaderboard = sorted(self.leaderboard, key=lambda x: x[metric_col], reverse=True)

        # Train best model on full training data
        self.best_model_name = self.leaderboard[0]["Model"]
        best_clf = models[self.best_model_name]
        self.trained_pipeline = Pipeline([
            ("preprocessor", self.preprocessor),
            ("model", best_clf),
        ])
        self.trained_pipeline.fit(self.X_train, self.y_train)
        self.best_model = self.trained_pipeline.named_steps["model"]

        if progress_callback:
            progress_callback(1.0, f"✅ Best model: {self.best_model_name}")

        # Compute SHAP if available
        if HAS_SHAP:
            try:
                X_train_transformed = self.trained_pipeline.named_steps["preprocessor"].transform(self.X_train)
                explainer = shap.TreeExplainer(self.best_model) if hasattr(self.best_model, "estimators_") \
                    else shap.LinearExplainer(self.best_model, X_train_transformed)
                self.shap_values = explainer.shap_values(X_train_transformed[:200])
                self.shap_explainer = explainer
            except Exception:
                self.shap_values = None

        return self

    def evaluate(self) -> dict:
        """Evaluate the best model on the test set."""
        y_pred = self.trained_pipeline.predict(self.X_test)

        metrics = {}
        if self.task_type == "classification":
            metrics["Accuracy"] = round(accuracy_score(self.y_test, y_pred), 4)
            metrics["F1 Score"] = round(f1_score(self.y_test, y_pred, average="weighted"), 4)
            try:
                y_prob = self.trained_pipeline.predict_proba(self.X_test)
                metrics["ROC-AUC"] = round(roc_auc_score(self.y_test, y_prob,
                                                           multi_class="ovr", average="weighted"), 4)
            except Exception:
                pass
            metrics["Confusion Matrix"] = confusion_matrix(self.y_test, y_pred).tolist()
            metrics["Classification Report"] = classification_report(
                self.y_test, y_pred,
                target_names=[str(c) for c in self.label_encoder.classes_] if self.label_encoder else None,
                output_dict=True
            )
        else:
            metrics["R²"] = round(r2_score(self.y_test, y_pred), 4)
            metrics["MAE"] = round(mean_absolute_error(self.y_test, y_pred), 4)
            metrics["RMSE"] = round(np.sqrt(mean_squared_error(self.y_test, y_pred)), 4)
            metrics["MAPE"] = round(
                np.mean(np.abs((self.y_test - y_pred) / (np.abs(self.y_test) + 1e-8))) * 100, 2
            )

        return metrics

    def predict(self, input_df: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data."""
        preds = self.trained_pipeline.predict(input_df)
        if self.task_type == "classification" and self.label_encoder:
            return self.label_encoder.inverse_transform(preds)
        return preds

    def predict_proba(self, input_df: pd.DataFrame) -> Optional[np.ndarray]:
        """Return prediction probabilities for classification."""
        if self.task_type == "classification":
            try:
                return self.trained_pipeline.predict_proba(input_df)
            except Exception:
                return None
        return None

    def get_feature_importance(self) -> pd.DataFrame:
        """Extract feature importances from the best model."""
        try:
            model = self.best_model
            preprocessor = self.trained_pipeline.named_steps["preprocessor"]
            
            # Get feature names after transformation
            feature_names = []
            for name, transformer, cols in preprocessor.transformers_:
                if name == "num":
                    feature_names.extend(cols)
                elif name == "cat":
                    ohe = transformer.named_steps["encoder"]
                    feature_names.extend(ohe.get_feature_names_out(cols).tolist())
            
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
            elif hasattr(model, "coef_"):
                importances = np.abs(model.coef_).flatten()[:len(feature_names)]
            else:
                return pd.DataFrame()
            
            n = min(len(feature_names), len(importances))
            df = pd.DataFrame({
                "Feature": feature_names[:n],
                "Importance": importances[:n]
            }).sort_values("Importance", ascending=False).head(20)
            df["Importance"] = df["Importance"] / df["Importance"].sum()
            return df
        except Exception:
            return pd.DataFrame()

    def get_leaderboard_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.leaderboard)
