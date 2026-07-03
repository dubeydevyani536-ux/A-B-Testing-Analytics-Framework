"""
A/B Testing Analytics Framework
-------------------------------
Features:
1. Randomized user assignment into control and treatment
2. Synthetic event-level simulation for impressions, clicks, conversions, revenue
3. Automated experiment analysis
4. Two-proportion z-test for statistical significance
5. 95% confidence interval for treatment effect
6. Winner selection logic

Usage:
    python ab_testing_framework.py --simulate --n_users 20000
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class ExperimentResult:
    control_users: int
    treatment_users: int
    control_impressions: int
    treatment_impressions: int
    control_clicks: int
    treatment_clicks: int
    control_conversions: int
    treatment_conversions: int
    control_revenue: float
    treatment_revenue: float
    control_ctr: float
    treatment_ctr: float
    control_cvr: float
    treatment_cvr: float
    control_conversion_rate: float
    treatment_conversion_rate: float
    absolute_uplift: float
    relative_uplift_pct: float
    z_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    winner: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A/B Testing Analytics Framework")
    parser.add_argument("--simulate", action="store_true", help="Generate a synthetic experiment")
    parser.add_argument("--input_csv", type=str, default="", help="Path to an existing events CSV")
    parser.add_argument("--n_users", type=int, default=20000, help="Number of users for simulation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--control_conversion_rate", type=float, default=0.110, help="Baseline conversion rate")
    parser.add_argument(
        "--relative_uplift",
        type=float,
        default=0.118,
        help="Relative treatment uplift over control conversion rate",
    )
    parser.add_argument("--output_dir", type=str, default=".", help="Directory to save outputs")
    return parser.parse_args()


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def two_proportion_z_test(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float]:
    if n1 == 0 or n2 == 0:
        raise ValueError("Sample sizes must be positive.")
    p1 = x1 / n1
    p2 = x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se = math.sqrt(max(pooled * (1 - pooled) * (1 / n1 + 1 / n2), 1e-12))
    z = (p2 - p1) / se
    p_value = 2 * (1 - normal_cdf(abs(z)))
    return z, p_value


def difference_confidence_interval(x1: int, n1: int, x2: int, n2: int, alpha: float = 0.05) -> tuple[float, float]:
    p1 = x1 / n1
    p2 = x2 / n2
    diff = p2 - p1
    z_crit = 1.959963984540054
    se = math.sqrt(
        max((p1 * (1 - p1) / n1) + (p2 * (1 - p2) / n2), 1e-12)
    )
    return diff - z_crit * se, diff + z_crit * se


def safe_div(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0


def assign_variants(n_users: int, rng: np.random.Generator) -> pd.DataFrame:
    user_ids = np.arange(1, n_users + 1)
    variants = np.array(["A"] * (n_users // 2) + ["B"] * (n_users - n_users // 2))
    rng.shuffle(variants)
    return pd.DataFrame({"user_id": user_ids, "variant": variants})


def simulate_experiment(
    n_users: int,
    control_conversion_rate: float,
    relative_uplift: float,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    users = assign_variants(n_users, rng)

    treatment_conversion_rate = control_conversion_rate * (1 + relative_uplift)

    # Simulate user-level exposure intensity
    impressions = rng.poisson(lam=6, size=n_users) + 1

    # Variant-specific click-through probabilities
    click_prob_control = 0.180
    click_prob_treatment = 0.188

    clicks = np.where(
        users["variant"].eq("A"),
        rng.binomial(impressions, click_prob_control),
        rng.binomial(impressions, click_prob_treatment),
    )

    # Ensure at least one possible conversion opportunity for users with clicks
    click_positive = np.maximum(clicks, 1)

    conv_prob = np.where(
        users["variant"].eq("A"),
        control_conversion_rate,
        treatment_conversion_rate,
    )

    # Conversion defined at user level but still tied to click activity
    user_has_click = (clicks > 0).astype(int)
    conversions = rng.binomial(1, conv_prob) * user_has_click

    # Revenue only for converted users
    revenue = conversions * np.round(rng.normal(loc=120.0, scale=25.0, size=n_users).clip(20, None), 2)

    df = users.copy()
    df["impressions"] = impressions.astype(int)
    df["clicks"] = clicks.astype(int)
    df["conversions"] = conversions.astype(int)
    df["revenue"] = revenue.astype(float)
    return df


def analyze_experiment(df: pd.DataFrame) -> ExperimentResult:
    required_cols = {"user_id", "variant", "impressions", "clicks", "conversions"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    summary = (
        df.groupby("variant", as_index=False)
        .agg(
            users=("user_id", "nunique"),
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            conversions=("conversions", "sum"),
            revenue=("revenue", "sum") if "revenue" in df.columns else ("conversions", "sum"),
        )
        .sort_values("variant")
    )

    if set(summary["variant"]) != {"A", "B"}:
        raise ValueError("Expected exactly two variants: 'A' and 'B'.")

    a = summary.loc[summary["variant"] == "A"].iloc[0]
    b = summary.loc[summary["variant"] == "B"].iloc[0]

    control_ctr = safe_div(a["clicks"], a["impressions"])
    treatment_ctr = safe_div(b["clicks"], b["impressions"])

    control_cvr = safe_div(a["conversions"], a["clicks"])
    treatment_cvr = safe_div(b["conversions"], b["clicks"])

    control_cr = safe_div(a["conversions"], a["users"])
    treatment_cr = safe_div(b["conversions"], b["users"])

    absolute_uplift = treatment_cr - control_cr
    relative_uplift_pct = safe_div(absolute_uplift, control_cr) * 100

    z_stat, p_value = two_proportion_z_test(
        x1=int(a["conversions"]),
        n1=int(a["users"]),
        x2=int(b["conversions"]),
        n2=int(b["users"]),
    )
    ci_low, ci_high = difference_confidence_interval(
        x1=int(a["conversions"]),
        n1=int(a["users"]),
        x2=int(b["conversions"]),
        n2=int(b["users"]),
    )

    if p_value < 0.05 and absolute_uplift > 0:
        winner = "Treatment Wins"
    elif p_value < 0.05 and absolute_uplift < 0:
        winner = "Control Wins"
    else:
        winner = "No Significant Difference"

    return ExperimentResult(
        control_users=int(a["users"]),
        treatment_users=int(b["users"]),
        control_impressions=int(a["impressions"]),
        treatment_impressions=int(b["impressions"]),
        control_clicks=int(a["clicks"]),
        treatment_clicks=int(b["clicks"]),
        control_conversions=int(a["conversions"]),
        treatment_conversions=int(b["conversions"]),
        control_revenue=float(a["revenue"]),
        treatment_revenue=float(b["revenue"]),
        control_ctr=control_ctr,
        treatment_ctr=treatment_ctr,
        control_cvr=control_cvr,
        treatment_cvr=treatment_cvr,
        control_conversion_rate=control_cr,
        treatment_conversion_rate=treatment_cr,
        absolute_uplift=absolute_uplift,
        relative_uplift_pct=relative_uplift_pct,
        z_stat=z_stat,
        p_value=p_value,
        ci_low=ci_low,
        ci_high=ci_high,
        winner=winner,
    )


def save_outputs(df: pd.DataFrame, result: ExperimentResult, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    events_path = out / "ab_events.csv"
    summary_path = out / "ab_summary.csv"
    json_path = out / "ab_summary.json"

    df.to_csv(events_path, index=False)

    result_df = pd.DataFrame([asdict(result)])
    result_df.to_csv(summary_path, index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)

    print(f"Saved events to   : {events_path.resolve()}")
    print(f"Saved summary to  : {summary_path.resolve()}")
    print(f"Saved JSON to     : {json_path.resolve()}")


def print_report(result: ExperimentResult) -> None:
    print("\nA/B Test Summary")
    print("----------------")
    print(f"Control users            : {result.control_users}")
    print(f"Treatment users          : {result.treatment_users}")
    print(f"Control CTR              : {result.control_ctr:.4%}")
    print(f"Treatment CTR            : {result.treatment_ctr:.4%}")
    print(f"Control CVR              : {result.control_cvr:.4%}")
    print(f"Treatment CVR            : {result.treatment_cvr:.4%}")
    print(f"Control conversion rate  : {result.control_conversion_rate:.4%}")
    print(f"Treatment conversion rate: {result.treatment_conversion_rate:.4%}")
    print(f"Absolute uplift          : {result.absolute_uplift:.4%}")
    print(f"Relative uplift          : {result.relative_uplift_pct:.2f}%")
    print(f"Z statistic              : {result.z_stat:.4f}")
    print(f"P-value                  : {result.p_value:.6f}")
    print(f"95% CI (diff)            : [{result.ci_low:.4%}, {result.ci_high:.4%}]")
    print(f"Winner                   : {result.winner}")


def main() -> None:
    args = parse_args()

    if args.simulate:
        df = simulate_experiment(
            n_users=args.n_users,
            control_conversion_rate=args.control_conversion_rate,
            relative_uplift=args.relative_uplift,
            seed=args.seed,
        )
    elif args.input_csv:
        df = pd.read_csv(args.input_csv)
    else:
        raise ValueError("Provide either --simulate or --input_csv.")

    result = analyze_experiment(df)
    print_report(result)
    save_outputs(df, result, args.output_dir)


if __name__ == "__main__":
    main()
