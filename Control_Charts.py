import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Load data
df = pd.read_csv('production output.csv')

# Target (palitan kung iba column mo)
target = 'Processing_Time'

# Keep numeric features only
X = df.drop(columns=[target])
X = X.select_dtypes(include=np.number)
y = df[target]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
preds = model.predict(X_test)

# =========================
# CONTROL CHART SECTION
# =========================

residuals = pd.Series(y_test.values - preds)

mean_res = residuals.mean()
std_res = residuals.std()

ucl = mean_res + 3 * std_res
lcl = mean_res - 3 * std_res

outliers = residuals[(residuals > ucl) | (residuals < lcl)].index

print(f"Out-of-control points: {len(outliers)} ({len(outliers)/len(residuals)*100:.1f}%)")

# Plot
plt.figure(figsize=(10,5))
plt.plot(residuals.values, label='Residuals')

plt.axhline(mean_res, linestyle='--', label='Mean')
plt.axhline(ucl, linestyle='--', label='UCL (+3σ)')
plt.axhline(lcl, linestyle='--', label='LCL (-3σ)')

plt.scatter(outliers, residuals.iloc[outliers], color='red', label='Out-of-control')

plt.title('Shewhart Control Chart')
plt.legend()
plt.show()