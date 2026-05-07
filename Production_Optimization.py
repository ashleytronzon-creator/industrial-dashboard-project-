import numpy as np
import pandas as pd
import joblib
from scipy.optimize import minimize

# =========================
# LOAD MODEL
# =========================
model_package = joblib.load("full_model.pkl")

model = model_package["model"]
features = list(model_package["features"])

# =========================
# ACTUAL FEATURES MO
# =========================
feature_names = [
    "Energy_Consumption",
    "Machine_Availability"
]

# =========================
# BOUNDS (adjust realistic values mo)
# =========================
bounds = [
    (50, 300),     # Energy_Consumption
    (0, 1)         # Machine_Availability (if percentage)
]

# =========================
# OBJECTIVE FUNCTION
# =========================
def objective(x):

    input_data = pd.DataFrame(
        np.zeros((1, len(features))),
        columns=features
    )

    for i, col in enumerate(feature_names):
        if col in input_data.columns:
            input_data[col] = x[i]

    prediction = model.predict(input_data)[0]

    return -prediction  # maximize

# =========================
# INITIAL GUESS
# =========================
x0 = [150, 0.8]

# =========================
# OPTIMIZATION
# =========================
result = minimize(
    objective,
    x0=x0,
    bounds=bounds,
    method="SLSQP"
)

# =========================
# OUTPUT
# =========================
print("\n✅ OPTIMAL SETTINGS FOUND")
for i, col in enumerate(feature_names):
    print(f"{col}: {result.x[i]:.4f}")

print(f"\n📈 Max Predicted Processing Time: {-result.fun:.4f}")

