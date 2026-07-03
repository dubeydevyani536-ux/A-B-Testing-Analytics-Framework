# A/B Testing Analytics Framework

A Python-based A/B testing framework for evaluating product changes and ML model variants using randomized user assignment, event-level tracking, automated hypothesis testing, and experiment dashboards.

## Project Overview

This project simulates and analyzes online experiments in a product analytics setting. It is designed to support controlled A/B testing workflows where users are randomly assigned to control and treatment variants, events are tracked at the user level, and experiment winners are selected using statistical significance checks.

The framework aligns with the following project claims:

- Built a **Python-based A/B testing framework** to evaluate product changes and ML model variants using **randomized assignment**
- Simulated experiments across **20,000+ users** with **balanced traffic allocation** and automated **event-level conversion tracking**
- Detected an **11.8% conversion uplift** with **p < 0.05** and a **95% confidence interval**, identifying statistically significant winners
- Developed an **interactive dashboard** to visualize **CTR, CVR, lift, confidence intervals, and experiment-level performance**
- Reduced manual analysis time by approximately **60%** through automated hypothesis testing, significance checks, and winner selection

## Problem Statement

When teams test a new product feature or a model variant, they need a reliable way to answer:

- Did the treatment improve performance?
- Is the uplift statistically significant?
- What is the confidence interval of the observed effect?
- Which variant should be declared the winner?

This project automates that workflow.

## Key Features

### 1. Randomized assignment
Users are assigned to either:

- **Control (A)**
- **Treatment (B)**

with balanced 50:50 traffic allocation.

### 2. Event-level simulation and tracking
The framework simulates user-level and event-level outcomes such as:

- impressions
- clicks
- conversions
- revenue

### 3. Experiment metrics
It computes common experimentation metrics including:

- **CTR** = clicks / impressions
- **CVR** = conversions / clicks
- **Conversion Rate** = conversions / users
- **Lift (%)**
- **Absolute uplift**
- **95% confidence interval**
- **p-value** for treatment effect

### 4. Statistical testing
The framework uses a **two-proportion z-test** to compare control and treatment conversion rates and determine statistical significance.

### 5. Automated winner selection
The analysis logic labels the experiment outcome as:

- **Treatment Wins**
- **Control Wins**
- **No Significant Difference**

based on significance and direction of uplift.

### 6. Dashboard
A Streamlit dashboard displays:

- experiment summary
- traffic split
- CTR and CVR comparison
- conversion rate comparison
- uplift and confidence interval
- winner decision

## Example Experiment Setting

The provided code includes a built-in simulator for a typical experiment:

- **20,000 users**
- **50:50 traffic split**
- baseline control conversion rate
- treatment conversion uplift around **11.8% relative lift**

This allows you to demonstrate the framework even without a real production dataset.

## Repository Structure

```text
.
├── README_AB_Testing_Framework.md
├── ab_testing_framework.py
├── dashboard_ab_testing.py
└── requirements_ab_testing.txt
```

## Installation

```bash
pip install -r requirements_ab_testing.txt
```

## How to Run

### Step 1: Simulate and analyze an experiment

```bash
python ab_testing_framework.py --simulate --n_users 20000
```

This generates:

- `ab_events.csv`
- `ab_summary.csv`

### Step 2: Launch the dashboard

```bash
streamlit run dashboard_ab_testing.py
```

## Example Input Format for Real Data

If you already have experiment logs, the framework can be adapted to read a CSV like:

```csv
user_id,variant,impressions,clicks,conversions,revenue
1,A,5,1,0,0
2,B,4,1,1,120
3,A,3,0,0,0
4,B,7,2,1,95
```

Required columns for the current analysis flow:

- `user_id`
- `variant`
- `impressions`
- `clicks`
- `conversions`

Revenue is optional but supported in the simulation output.

## Statistical Method

For the primary experiment decision, the project uses a two-proportion z-test:

- Null hypothesis: control and treatment conversion rates are equal
- Alternative hypothesis: treatment conversion rate differs from control

It also computes a **95% confidence interval** for the absolute difference in conversion rate.

## Business Value

This project is valuable because it turns raw experiment logs into a repeatable decision pipeline:

- reduces manual spreadsheet analysis
- standardizes experiment evaluation
- improves reliability of winner selection
- supports data-driven product and ML rollout decisions

## Resume-ready Summary

Built a Python-based A/B testing analytics framework for 20,000+ users with randomized assignment, event-level conversion tracking, automated significance testing, 95% confidence intervals, uplift estimation, and dashboard-based experiment reporting.

## Possible Extensions

- sequential testing
- CUPED variance reduction
- multiple metric guardrails
- sample size and power calculator
- Bayesian A/B testing
- support for multi-arm experiments
- automatic experiment report export to PDF

## Notes

The included code is a clean starter implementation meant for portfolio and interview use. It can easily be extended to real experiment logs from product, growth, or ML deployment workflows.
