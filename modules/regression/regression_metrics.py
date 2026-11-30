import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

print("=" * 72)
print("REGRESSION METRICS: MAE, MSE, RMSE, R² & ADJUSTED R²")
print("=" * 72)


def adjusted_r2_score(r2: float, n_samples: int, n_features: int) -> float:
    """Compute Adjusted R² penalizing extra features relative to sample size."""
    if n_samples <= n_features + 1:
        raise ValueError("n_samples must be greater than n_features + 1.")
    return float(1.0 - ((1.0 - r2) * (n_samples - 1)) / (n_samples - n_features - 1))


def evaluate_regression(X_train, X_test, y_train, y_test, label: str) -> dict:
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))
    adj_r2 = adjusted_r2_score(r2, n_samples=len(X_test), n_features=X_test.shape[1])

    print(f"\n--- {label} (features={X_test.shape[1]}) ---")
    print(f"  MAE:         {mae:.4f}")
    print(f"  MSE:         {mse:.4f}")
    print(f"  RMSE:        {rmse:.4f}")
    print(f"  R² Score:    {r2:.4f}")
    print(f"  Adjusted R²: {adj_r2:.4f}")

    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2, "adj_r2": adj_r2}


# -----------------------------------------------------------
# 1. BASE DATASET: CGPA -> PACKAGE (LPA)
# -----------------------------------------------------------
np.random.seed(42)
n_students = 200

cgpa = np.round(np.random.uniform(5.0, 9.6, size=n_students), 2)
iq_score = np.round(np.random.normal(105.0, 12.0, size=n_students), 1)
noise = np.random.normal(0.0, 0.35, size=n_students)

package_lpa = np.round(0.55 * cgpa + 0.025 * (iq_score - 105.0) - 0.85 + noise, 2)
irrelevant_col = np.round(np.random.uniform(0.0, 100.0, size=n_students), 2)

df = pd.DataFrame({
    "cgpa": cgpa,
    "iq_score": iq_score,
    "irrelevant_feature": irrelevant_col,
    "package_lpa": package_lpa,
})

# Case A: Single input feature (cgpa)
X_tr, X_te, y_tr, y_te = train_test_split(df[["cgpa"]], df["package_lpa"], test_size=0.2, random_state=42)
res_base = evaluate_regression(X_tr, X_te, y_tr, y_te, "Case A: CGPA Only")

# Case B: Adding an irrelevant feature (cgpa + irrelevant_feature)
X_tr_irr, X_te_irr, y_tr_irr, y_te_irr = train_test_split(
    df[["cgpa", "irrelevant_feature"]], df["package_lpa"], test_size=0.2, random_state=42
)
res_irr = evaluate_regression(X_tr_irr, X_te_irr, y_tr_irr, y_te_irr, "Case B: CGPA + Irrelevant Column")

# Case C: Adding a genuinely informative feature (cgpa + iq_score)
X_tr_inf, X_te_inf, y_tr_inf, y_te_inf = train_test_split(
    df[["cgpa", "iq_score"]], df["package_lpa"], test_size=0.2, random_state=42
)
res_inf = evaluate_regression(X_tr_inf, X_te_inf, y_tr_inf, y_te_inf, "Case C: CGPA + Informative IQ Column")

print("\n--- Summary Check ---")
print(f"Irrelevant column -> R² delta: {res_irr['r2'] - res_base['r2']:+.4f} | Adjusted R² delta: {res_irr['adj_r2'] - res_base['adj_r2']:+.4f}")
print(f"Informative column -> R² delta: {res_inf['r2'] - res_base['r2']:+.4f} | Adjusted R² delta: {res_inf['adj_r2'] - res_base['adj_r2']:+.4f}")