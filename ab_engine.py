"""
A/B Testing Engine — Statistical significance testing, power analysis,
effect size calculation, and sequential testing.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, mannwhitneyu, ttest_ind, fisher_exact
from typing import Tuple, Optional
import warnings
warnings.filterwarnings("ignore")


def cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Calculate Cohen's d effect size."""
    pooled_std = np.sqrt((np.std(group_a, ddof=1) ** 2 + np.std(group_b, ddof=1) ** 2) / 2)
    if pooled_std == 0:
        return 0.0
    return (np.mean(group_b) - np.mean(group_a)) / pooled_std


def interpret_effect_size(d: float) -> Tuple[str, str]:
    """Interpret Cohen's d effect size."""
    d = abs(d)
    if d < 0.2:
        return "Negligible", "🔵"
    elif d < 0.5:
        return "Small", "🟡"
    elif d < 0.8:
        return "Medium", "🟠"
    else:
        return "Large", "🔴"


def calculate_sample_size(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True
) -> int:
    """
    Calculate required sample size per group for a proportion test.
    
    Args:
        baseline_rate: Current conversion rate (0-1)
        mde: Minimum detectable effect (relative, e.g. 0.10 = 10% lift)
        alpha: Significance level
        power: Statistical power
        two_sided: Whether test is two-sided
    
    Returns:
        Required sample size per group
    """
    target_rate = baseline_rate * (1 + mde)
    p = (baseline_rate + target_rate) / 2
    
    z_alpha = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    z_beta = stats.norm.ppf(power)
    
    n = (
        (z_alpha * np.sqrt(2 * p * (1 - p)) + z_beta * np.sqrt(
            baseline_rate * (1 - baseline_rate) + target_rate * (1 - target_rate)
        )) ** 2
    ) / (baseline_rate - target_rate) ** 2
    
    return int(np.ceil(n))


def run_proportion_test(
    conversions_a: int, visitors_a: int,
    conversions_b: int, visitors_b: int,
    alpha: float = 0.05
) -> dict:
    """
    Run proportion z-test (conversion rate comparison).
    Most common A/B test for conversion rates.
    """
    rate_a = conversions_a / visitors_a
    rate_b = conversions_b / visitors_b
    lift = (rate_b - rate_a) / rate_a * 100

    # Chi-square test
    contingency = [[conversions_a, visitors_a - conversions_a],
                   [conversions_b, visitors_b - conversions_b]]
    chi2, p_value, dof, _ = chi2_contingency(contingency)
    z_stat = np.sqrt(chi2)
    
    # Confidence intervals (Wilson method)
    def wilson_ci(n_s, n, z=1.96):
        p_hat = n_s / n
        denom = 1 + z**2 / n
        center = (p_hat + z**2 / (2 * n)) / denom
        margin = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
        return center - margin, center + margin

    ci_a = wilson_ci(conversions_a, visitors_a)
    ci_b = wilson_ci(conversions_b, visitors_b)

    # Practical significance
    effect_size = abs(rate_b - rate_a) / np.sqrt((rate_a + rate_b) / 2 * (1 - (rate_a + rate_b) / 2) + 1e-8)
    
    return {
        "test_type": "Proportion Z-Test (Chi-Square)",
        "rate_a": rate_a,
        "rate_b": rate_b,
        "lift_pct": lift,
        "z_stat": z_stat,
        "chi2": chi2,
        "p_value": p_value,
        "significant": p_value < alpha,
        "ci_a": ci_a,
        "ci_b": ci_b,
        "winner": "B" if (rate_b > rate_a and p_value < alpha) else ("A" if (rate_a > rate_b and p_value < alpha) else "No winner"),
        "effect_size": effect_size,
    }


def run_means_test(
    data_a: np.ndarray,
    data_b: np.ndarray,
    alpha: float = 0.05,
    test: str = "auto"
) -> dict:
    """
    Run means comparison test (t-test or Mann-Whitney U).
    Best for revenue per user, session duration, etc.
    """
    data_a = np.array(data_a, dtype=float)
    data_b = np.array(data_b, dtype=float)

    # Check normality (Shapiro-Wilk if n < 5000)
    n_a, n_b = len(data_a), len(data_b)
    
    if test == "auto":
        if n_a < 50 or n_b < 50:
            try:
                _, p_norm_a = stats.shapiro(data_a[:5000])
                _, p_norm_b = stats.shapiro(data_b[:5000])
                is_normal = p_norm_a > 0.05 and p_norm_b > 0.05
            except Exception:
                is_normal = True
        else:
            is_normal = True  # CLT applies for large samples
    else:
        is_normal = test == "ttest"

    # Choose test
    if is_normal or n_a > 30:
        stat, p_value = ttest_ind(data_a, data_b, equal_var=False)
        test_name = "Welch's t-Test"
    else:
        stat, p_value = mannwhitneyu(data_a, data_b, alternative="two-sided")
        test_name = "Mann-Whitney U Test"

    d = cohens_d(data_a, data_b)
    effect_label, effect_emoji = interpret_effect_size(d)
    
    # Confidence interval for difference in means
    se = np.sqrt(np.var(data_a, ddof=1) / n_a + np.var(data_b, ddof=1) / n_b)
    t_crit = stats.t.ppf(0.975, df=min(n_a, n_b) - 1)
    diff = np.mean(data_b) - np.mean(data_a)
    ci_diff = (diff - t_crit * se, diff + t_crit * se)

    lift = (np.mean(data_b) - np.mean(data_a)) / (np.mean(data_a) + 1e-8) * 100

    return {
        "test_type": test_name,
        "mean_a": np.mean(data_a),
        "mean_b": np.mean(data_b),
        "std_a": np.std(data_a, ddof=1),
        "std_b": np.std(data_b, ddof=1),
        "n_a": n_a,
        "n_b": n_b,
        "stat": stat,
        "p_value": p_value,
        "significant": p_value < alpha,
        "cohens_d": d,
        "effect_label": effect_label,
        "effect_emoji": effect_emoji,
        "ci_diff": ci_diff,
        "lift_pct": lift,
        "winner": "B" if (np.mean(data_b) > np.mean(data_a) and p_value < alpha)
                  else ("A" if (np.mean(data_a) > np.mean(data_b) and p_value < alpha) else "No winner"),
    }


def run_bayesian_ab(
    conversions_a: int, visitors_a: int,
    conversions_b: int, visitors_b: int,
    n_samples: int = 100_000
) -> dict:
    """
    Bayesian A/B test using Beta-Binomial model.
    Returns probability that B > A.
    """
    # Beta posterior (Beta(alpha=conversions+1, beta=failures+1) with Uniform prior)
    samples_a = np.random.beta(conversions_a + 1, visitors_a - conversions_a + 1, n_samples)
    samples_b = np.random.beta(conversions_b + 1, visitors_b - conversions_b + 1, n_samples)

    prob_b_better = np.mean(samples_b > samples_a)
    expected_lift = np.mean((samples_b - samples_a) / (samples_a + 1e-8)) * 100
    
    # Credible interval for the difference
    diff_samples = samples_b - samples_a
    ci_95 = (np.percentile(diff_samples, 2.5), np.percentile(diff_samples, 97.5))

    return {
        "prob_b_better": prob_b_better,
        "prob_a_better": 1 - prob_b_better,
        "expected_lift_pct": expected_lift,
        "credible_interval_95": ci_95,
        "samples_a": samples_a[:1000],  # for plotting
        "samples_b": samples_b[:1000],
        "winner": "B" if prob_b_better > 0.95 else ("A" if prob_b_better < 0.05 else "Inconclusive"),
        "confidence": f"{max(prob_b_better, 1 - prob_b_better) * 100:.1f}%",
    }


def check_srm(visitors_a: int, visitors_b: int, expected_split: float = 0.5) -> dict:
    """
    Sample Ratio Mismatch check — detects if traffic split is unexpected,
    which could invalidate the experiment.
    """
    total = visitors_a + visitors_b
    expected_a = total * expected_split
    expected_b = total * (1 - expected_split)
    
    chi2_stat = ((visitors_a - expected_a) ** 2 / expected_a + 
                 (visitors_b - expected_b) ** 2 / expected_b)
    p_value = 1 - stats.chi2.cdf(chi2_stat, df=1)
    actual_split = visitors_a / total

    return {
        "has_srm": p_value < 0.01,
        "p_value": p_value,
        "actual_split": actual_split,
        "expected_split": expected_split,
        "chi2": chi2_stat,
    }


def sequential_test_results(
    daily_conversions_a: list,
    daily_visitors_a: list,
    daily_conversions_b: list,
    daily_visitors_b: list,
    alpha: float = 0.05
) -> pd.DataFrame:
    """
    Simulate sequential testing results day by day.
    Useful for showing how significance evolved over time.
    """
    records = []
    cum_conv_a, cum_vis_a, cum_conv_b, cum_vis_b = 0, 0, 0, 0
    
    for i in range(len(daily_visitors_a)):
        cum_conv_a += daily_conversions_a[i]
        cum_vis_a += daily_visitors_a[i]
        cum_conv_b += daily_conversions_b[i]
        cum_vis_b += daily_visitors_b[i]
        
        if cum_vis_a > 0 and cum_vis_b > 0:
            r = run_proportion_test(cum_conv_a, cum_vis_a, cum_conv_b, cum_vis_b, alpha)
            records.append({
                "Day": i + 1,
                "Rate A": round(cum_conv_a / cum_vis_a, 4),
                "Rate B": round(cum_conv_b / cum_vis_b, 4),
                "p-value": round(r["p_value"], 4),
                "Significant": r["significant"],
                "Lift (%)": round(r["lift_pct"], 2),
            })
    
    return pd.DataFrame(records)
