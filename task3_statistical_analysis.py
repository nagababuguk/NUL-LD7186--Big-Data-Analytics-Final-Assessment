import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Load preprocessed dataset
df = pd.read_csv("FB_stock_processed.csv")

# Extract daily returns
returns = df["Daily_Return"].dropna()

# Set significance level
alpha = 0.05

# ==========================================
# RQ1: Normality of Daily Stock Returns
# ==========================================

print("RQ1: Normality of Daily Stock Returns")
print("Sample size:", len(returns))

# Calculate skewness and excess kurtosis
print(f"Skewness: {returns.skew():.4f}")
print(f"Excess kurtosis: {returns.kurt():.4f}")

# Jarque-Bera test
jb_stat, jb_p = stats.jarque_bera(returns)

print("\nJarque-Bera Test")
print(f"Test statistic: {jb_stat:.4f}")
print(f"P-value: {jb_p:.6e}")

if jb_p < alpha:
    print("Decision: Reject H0")
else:
    print("Decision: Fail to reject H0")

# Shapiro-Wilk test
sw_stat, sw_p = stats.shapiro(returns)

print("\nShapiro-Wilk Test")
print(f"Test statistic: {sw_stat:.4f}")
print(f"P-value: {sw_p:.6e}")

if sw_p < alpha:
    print("Decision: Reject H0")
else:
    print("Decision: Fail to reject H0")

    # ==========================================
# RQ1: Normal Q-Q Plot
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

# Generate normal Q-Q plot
stats.probplot(returns, dist="norm", plot=ax)

# Customise plot appearance
ax.get_lines()[0].set_color("navy")
ax.get_lines()[0].set_markersize(3)
ax.get_lines()[1].set_color("red")

# Add title and axis labels
ax.set_title("Normal Q-Q Plot of Meta Daily Returns")
ax.set_xlabel("Theoretical Quantiles")
ax.set_ylabel("Observed Daily Returns")

ax.grid(alpha=0.3)

plt.tight_layout()

# Save figure for report and GitHub
plt.savefig("Figure_16.png", dpi=300,
            bbox_inches="tight")

plt.show()

# ==========================================
# RQ2: Weekday Effects on Daily Returns
# ==========================================

print("\nRQ2: Weekday Effects on Daily Returns")

# Define weekday order
weekdays = ["Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday"]

# Group daily returns by weekday
groups = [
    df.loc[df["Weekday"] == day, "Daily_Return"].dropna()
    for day in weekdays
]

# Calculate descriptive statistics
summary = df.groupby("Weekday")["Daily_Return"].agg(
    ["count", "mean", "median", "std"]
).reindex(weekdays)

print("\nWeekday Descriptive Statistics:")
print(summary.round(6))

# Perform Kruskal-Wallis test
kw_stat, kw_p = stats.kruskal(*groups)

# Calculate sample size and degrees of freedom
k = len(groups)
n = sum(len(group) for group in groups)
dof = k - 1

# Calculate epsilon-squared effect size
epsilon_squared = kw_stat / (n - 1)

# Display statistical results
print("\nKruskal-Wallis Test")
print(f"Sample size: {n}")
print(f"Test statistic: {kw_stat:.4f}")
print(f"Degrees of freedom: {dof}")
print(f"P-value: {kw_p:.6e}")
print(f"Epsilon-squared: {epsilon_squared:.6f}")
print(f"Significance level: {alpha}")

# Hypothesis decision
if kw_p < alpha:
    print("Decision: Reject H0")
else:
    print("Decision: Fail to reject H0")

    # ==========================================
# RQ2: Weekday Return Distribution
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

# Convert daily returns to percentages
weekday_returns = [group * 100 for group in groups]

# Create weekday boxplot
ax.boxplot(
    weekday_returns,
    tick_labels=weekdays,
    patch_artist=True,
    boxprops=dict(facecolor="lightblue"),
    medianprops=dict(color="red", linewidth=2)
)

# Add zero-return reference line
ax.axhline(0, color="grey", linestyle="--")

# Add title and axis labels
ax.set_title("Distribution of Meta Daily Returns by Weekday")
ax.set_xlabel("Weekday")
ax.set_ylabel("Daily Return (%)")

ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

# Save figure for report and GitHub
plt.savefig("Figure_19.png", dpi=300,
            bbox_inches="tight")

plt.close(fig)

# ==========================================
# RQ3: Volatility Differences Between Periods
# ==========================================

print("\nRQ3: Volatility Differences Between Periods")

# Separate daily returns into two periods
pre_2022 = df.loc[
    df["Period"] == "2012-2021", "Daily_Return"
].dropna()

from_2022 = df.loc[
    df["Period"] == "2022-2026", "Daily_Return"
].dropna()

# Calculate descriptive statistics
period_summary = df.groupby("Period")["Daily_Return"].agg(
    ["count", "mean", "median", "std", "var"]
)

print("\nPeriod Descriptive Statistics:")
print(period_summary.round(6))

# Perform median-centred Levene's test
levene_stat, levene_p = stats.levene(
    pre_2022, from_2022, center="median"
)

# Calculate variance ratio
variance_ratio = from_2022.var() / pre_2022.var()

# Display statistical results
print("\nMedian-Centred Levene's Test")
print(f"Sample size: {len(pre_2022) + len(from_2022)}")
print(f"Test statistic: {levene_stat:.4f}")
print(f"P-value: {levene_p:.6e}")
print(f"Variance ratio: {variance_ratio:.4f}")
print(f"Significance level: {alpha}")

# Hypothesis decision
if levene_p < alpha:
    print("Decision: Reject H0")
else:
    print("Decision: Fail to reject H0")
# ==========================================
# RQ3: Volatility Comparison Visualisation
# ==========================================

periods = ["2012-2021", "2022-2026"]

volatility = [
    pre_2022.std() * 100,
    from_2022.std() * 100
]

fig, ax = plt.subplots(figsize=(8, 6))

bars = ax.bar(
    periods,
    volatility,
    color=["steelblue", "darkorange"],
    edgecolor="black",
    width=0.5
)

ax.bar_label(bars, fmt="%.4f%%", padding=5)

ax.set_title("Comparison of Meta Daily Return Volatility")
ax.set_xlabel("Time Period")
ax.set_ylabel("Standard Deviation of Daily Returns (%)")

ax.set_ylim(0, max(volatility) * 1.2)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.tight_layout()

# Save the specific figure before closing
fig.savefig(
    "Figure_22.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("Figure 22 saved successfully.")

# ==========================================
# RQ4: Trading Volume and Absolute Returns
# ==========================================

print("\nRQ4: Trading Volume and Absolute Returns")

# Select relevant variables
rq4_data = df[["Volume", "Abs_Return"]].dropna()

volume = rq4_data["Volume"]
abs_returns = rq4_data["Abs_Return"]

# Calculate descriptive statistics
print("\nDescriptive Statistics:")
print(rq4_data.describe().round(6))

# Perform Spearman's rank correlation test
spearman_stat, spearman_p = stats.spearmanr(
    volume, abs_returns
)

# Display statistical results
print("\nSpearman's Rank Correlation Test")
print(f"Sample size: {len(rq4_data)}")
print(f"Correlation coefficient: {spearman_stat:.6f}")
print(f"P-value: {spearman_p:.6e}")
print(f"Significance level: {alpha}")

# Identify direction of relationship
if spearman_stat > 0:
    print("Direction: Positive correlation")
elif spearman_stat < 0:
    print("Direction: Negative correlation")
else:
    print("Direction: No correlation")

# Hypothesis decision
if spearman_p < alpha:
    print("Decision: Reject H0")
else:
    print("Decision: Fail to reject H0")

    # ==========================================
# RQ4: Trading Volume and Absolute Returns
# Scatter Plot
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

# Convert variables into readable units
volume_millions = volume / 1_000_000
returns_percent = abs_returns * 100

# Create scatter plot
ax.scatter(
    volume_millions,
    returns_percent,
    color="steelblue",
    alpha=0.4,
    s=15
)

# Add title and axis labels
ax.set_title("Trading Volume and Absolute Daily Returns")
ax.set_xlabel("Trading Volume (Millions of Shares)")
ax.set_ylabel("Absolute Daily Return (%)")

# Display Spearman correlation coefficient
ax.text(
    0.97, 0.95,
    f"Spearman's rho = {spearman_stat:.4f}",
    transform=ax.transAxes,
    horizontalalignment="right",
    verticalalignment="top",
    bbox=dict(facecolor="white", alpha=0.9)
)

ax.grid(alpha=0.3)

fig.tight_layout()

# Save figure for report and GitHub
fig.savefig(
    "Figure_25.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("Figure 25 saved successfully.")

# ==========================================
# 2.3.3 Assumption Checks
# Autocorrelation Analysis
# ==========================================

print("\nAssumption Checks: Autocorrelation Analysis")

# Extract daily and absolute returns
daily_returns = df["Daily_Return"].dropna()
absolute_returns = daily_returns.abs()

# Define lag periods
lags = [1, 5, 10, 20]

# Calculate autocorrelation
acf_results = pd.DataFrame({
    "Lag": lags,
    "Daily Returns": [
        daily_returns.autocorr(lag=lag)
        for lag in lags
    ],
    "Absolute Returns": [
        absolute_returns.autocorr(lag=lag)
        for lag in lags
    ]
})

# Display results
print("\nAutocorrelation Results:")
print(acf_results.round(6).to_string(index=False))

# Approximate 95% reference bounds
confidence_bound = 1.96 / np.sqrt(len(daily_returns))

print(f"\nApproximate 95% reference bounds:")
print(f"Lower bound: {-confidence_bound:.6f}")
print(f"Upper bound: {confidence_bound:.6f}")

# ==========================================
# Figure 28: Autocorrelation Comparison
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(lags))
width = 0.35

# Plot daily return autocorrelation
ax.bar(
    x - width / 2,
    acf_results["Daily Returns"],
    width,
    label="Daily Returns",
    color="steelblue"
)

# Plot absolute return autocorrelation
ax.bar(
    x + width / 2,
    acf_results["Absolute Returns"],
    width,
    label="Absolute Returns",
    color="darkorange"
)

# Add approximate 95% reference bounds
ax.axhline(
    confidence_bound,
    color="red",
    linestyle="--",
    label="Approximate 95% Reference Bounds"
)

ax.axhline(
    -confidence_bound,
    color="red",
    linestyle="--"
)

ax.axhline(0, color="black", linewidth=0.8)

# Add title and axis labels
ax.set_title("Autocorrelation of Meta Daily and Absolute Returns")
ax.set_xlabel("Lag (Trading Days)")
ax.set_ylabel("Autocorrelation Coefficient")

ax.set_xticks(x)
ax.set_xticklabels(lags)

ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

# Save figure for report and GitHub
fig.savefig(
    "Figure_28.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("Figure 28 saved successfully.")

