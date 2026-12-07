import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

print("=" * 72)
print("LINEAR REGRESSION DIAGNOSTICS: TESTING THE 5 CORE ASSUMPTIONS")
print("=" * 72)


def compute_vif(X_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor: VIF_j = 1 / (1 - R_j^2)."""
    vif_records = []
    cols = list(X_df.columns)
    for col in cols:
        other_cols = [c for c in cols if c != col]
        r2_j = LinearRegression().fit(X_df[other_cols], X_df[col]).score(X_df[other_cols], X_df[col])
        vif_val = float("inf") if np.isclose(r2_j, 1.0) else 1.0 / (1.0 - r2_j)
        vif_records.append({"feature": col, "R2_with_others": r2_j, "VIF": vif_val})
    return pd.DataFrame(vif_records)


def durbin_watson_stat(residuals: np.ndarray) -> float:
    """Compute Durbin-Watson statistic (~2.0 indicates zero autocorrelation)."""
    diff_sq = np.sum(np.diff(residuals) ** 2)
    total_sq = np.sum(residuals ** 2)
    return float(diff_sq / total_sq)


# -----------------------------------------------------------
# 1. GENERATE DATASET & FIT MULTIPLE LINEAR REGRESSION
# -----------------------------------------------------------
X, y = make_regression(
    n_samples=250,
    n_features=3,
    n_informative=3,
    noise=18.0,
    random_state=42,
)

feature_cols = ["feature_1", "feature_2", "feature_3"]
df = pd.DataFrame(X, columns=feature_cols)
df["target"] = y

X_train, X_test, y_train, y_test = train_test_split(
    df[feature_cols], df["target"], test_size=0.25, random_state=42
)

lr = LinearRegression().fit(X_train, y_train)
y_pred = lr.predict(X_test)
residuals = y_test.values - y_pred

# -----------------------------------------------------------
# 2. QUANTITATIVE CHECKS FOR ALL 5 ASSUMPTIONS
# -----------------------------------------------------------
# Assumption 1: Linear correlations with target
print("\n[1] Linear Relationship (Pearson r with Target):")
for col in feature_cols:
    r_val, _ = stats.pearsonr(df[col], df["target"])
    print(f"    {col} vs target -> r = {r_val:+.4f}")

# Assumption 2: Multicollinearity via VIF
vif_df = compute_vif(X_train)
print("\n[2] Multicollinearity Check (VIF < 5 means independent features):")
for _, row in vif_df.iterrows():
    print(f"    {row['feature']} -> VIF = {row['VIF']:.4f}")

# Assumption 3: Normality of Residuals (Shapiro-Wilk test)
shapiro_stat, shapiro_p = stats.shapiro(residuals)
print(
    f"\n[3] Normality of Residuals: Mean = {residuals.mean():+.4f} | "
    f"Shapiro-Wilk p-value = {shapiro_p:.4f} ({'Normal' if shapiro_p > 0.05 else 'Non-normal'})"
)

# Assumption 4: Homoscedasticity (Compare residual std in lower vs upper predicted halves)
median_pred = np.median(y_pred)
std_lower = float(np.std(residuals[y_pred <= median_pred]))
std_upper = float(np.std(residuals[y_pred > median_pred]))
spread_ratio = max(std_lower, std_upper) / max(min(std_lower, std_upper), 1e-8)
print(
    f"\n[4] Homoscedasticity Check: Lower-half residual std = {std_lower:.2f} | "
    f"Upper-half residual std = {std_upper:.2f} (Ratio = {spread_ratio:.2f}x)"
)

# Assumption 5: Autocorrelation of Residuals (Durbin-Watson ~ 2.0)
dw_val = durbin_watson_stat(residuals)
print(f"\n[5] Autocorrelation Check: Durbin-Watson = {dw_val:.4f} (Target ~ 2.00)")

# -----------------------------------------------------------
# 3. GENERATE 6-PANEL DIAGNOSTIC DASHBOARD
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))

# Panels 1-3: Assumption 1 (Linearity of each feature vs. Target)
for idx, col in enumerate(feature_cols):
    ax = axes[0, idx]
    ax.scatter(df[col], df["target"], color="steelblue", alpha=0.55, s=24)
    m_line, b_line = np.polyfit(df[col], df["target"], 1)
    x_sorted = np.sort(df[col].values)
    ax.plot(x_sorted, m_line * x_sorted + b_line, color="crimson", lw=2)
    ax.set_title(f"Assumption 1: {col} vs. Target")
    ax.set_xlabel(col)
    ax.set_ylabel("Target (Y)")
    ax.grid(True, linestyle=":", alpha=0.6)

# Panel 4: Assumption 3 (Residual Distribution + Normal PDF Overlay)
ax = axes[1, 0]
ax.hist(residuals, bins=16, density=True, color="steelblue", alpha=0.65, edgecolor="white", label="Residuals")
res_grid = np.linspace(residuals.min(), residuals.max(), 100)
ax.plot(
    res_grid,
    stats.norm.pdf(res_grid, loc=residuals.mean(), scale=residuals.std()),
    color="crimson",
    lw=2.2,
    label="Normal PDF",
)
ax.axvline(0, color="black", linestyle="--", lw=1)
ax.set_title(f"Assumption 3: Residual Normality (p={shapiro_p:.2f})")
ax.set_xlabel("Residual (y - ŷ)")
ax.set_ylabel("Density")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper right")

# Panel 5: Assumption 3 & 4 (Q-Q Plot for Normality)
ax = axes[1, 1]
stats.probplot(residuals, dist="norm", plot=ax)
ax.get_lines()[0].set_color("steelblue")
ax.get_lines()[0].set_markersize(5)
ax.get_lines()[1].set_color("crimson")
ax.get_lines()[1].set_linewidth(2)
ax.set_title("Assumption 3b: Q-Q Plot of Residuals")
ax.grid(True, linestyle=":", alpha=0.6)

# Panel 6: Assumption 4 & 5 (Residuals vs. Fitted Values for Homoscedasticity)
ax = axes[1, 2]
ax.scatter(y_pred, residuals, color="darkorange", alpha=0.8, edgecolors="k", linewidths=0.4)
ax.axhline(0, color="crimson", linestyle="--", lw=2, label="Zero Error Line")
ax.set_title(f"Assumption 4: Homoscedasticity (Spread Ratio={spread_ratio:.2f}x)")
ax.set_xlabel("Predicted Value (ŷ)")
ax.set_ylabel("Residual (y - ŷ)")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper right")

plt.tight_layout()
plt.savefig("visualizations/linear_regression_assumptions.png", dpi=150)
plt.close()
print("\nSaved diagnostic dashboard -> 'visualizations/linear_regression_assumptions.png'")