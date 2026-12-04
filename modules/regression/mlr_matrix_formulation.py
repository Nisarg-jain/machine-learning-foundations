import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

print("=" * 72)
print("MULTIPLE LINEAR REGRESSION (PART 1): MATRIX FORMULATION PROOF")
print("=" * 72)

# -----------------------------------------------------------
# 1. GENERATE MULTI-FEATURE DATASET (n=100 ROWS, m=3 FEATURES)
# -----------------------------------------------------------
X_raw, y_raw = make_regression(
    n_samples=100,
    n_features=3,
    n_informative=3,
    noise=15.0,
    random_state=42,
)

n_samples, m_features = X_raw.shape
y = y_raw.reshape(-1, 1)  # Column vector: (n x 1)

# Prepend column of 1s to construct Design Matrix X: (n x (m + 1))
ones_col = np.ones((n_samples, 1), dtype=float)
X_design = np.hstack([ones_col, X_raw])

print(f"\nRaw Feature Matrix Shape:   {X_raw.shape} (n={n_samples}, m={m_features})")
print(f"Augmented Design Matrix X:  {X_design.shape} (n x (m + 1))")
print(f"Target Column Vector y:     {y.shape} (n x 1)")

# -----------------------------------------------------------
# 2. VERIFY COMPACT PREDICTION EQUATION: y_hat = X @ beta
# -----------------------------------------------------------
sk_model = LinearRegression().fit(X_raw, y_raw)

# Stack [beta_0, beta_1, ..., beta_m] into ((m + 1) x 1) parameter vector
beta = np.concatenate([[sk_model.intercept_], sk_model.coef_]).reshape(-1, 1)
print(f"Parameter Vector beta:      {beta.shape} ((m + 1) x 1)")

y_hat_matrix = X_design @ beta
y_hat_sklearn = sk_model.predict(X_raw).reshape(-1, 1)

assert np.allclose(y_hat_matrix, y_hat_sklearn, atol=1e-10), "Matrix prediction mismatch!"
print("Check 1 Passed: y_hat = X @ beta matches sklearn.predict() to 1e-10.")

# -----------------------------------------------------------
# 3. VERIFY LOSS IDENTITIES: E = e^T @ e AND EXPANDED FORM
# -----------------------------------------------------------
e = y - y_hat_matrix  # Residual vector: (n x 1)

# Scalar sum of squared errors via elementwise sum vs. inner product e^T @ e
sse_loop = float(np.sum((y - y_hat_matrix) ** 2))
sse_matrix = float((e.T @ e).item())

# Expanded matrix form: y^T y - y^T X beta - beta^T X^T y + beta^T X^T X beta
term1 = y.T @ y
term2 = y.T @ X_design @ beta
term3 = beta.T @ X_design.T @ y
term4 = beta.T @ X_design.T @ X_design @ beta
sse_expanded = float((term1 - term2 - term3 + term4).item())

assert np.isclose(sse_loop, sse_matrix, atol=1e-8), "e^T @ e mismatch!"
assert np.isclose(sse_matrix, sse_expanded, atol=1e-8), "Expanded matrix loss mismatch!"
assert np.allclose(term2, term3, atol=1e-8), "Middle scalar terms are not equal!"

print(f"Check 2 Passed: Sum of Squared Errors = {sse_matrix:.4f} across all 3 forms.")
print(f"Check 3 Passed: y^T X beta ({term2.item():.4f}) == beta^T X^T y ({term3.item():.4f})")