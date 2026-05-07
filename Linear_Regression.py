import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


df = pd.read_csv('production output.csv')


print(df.columns)


df['output_lag1'] = df['Processing_Time'].shift(1)
df['rolling_mean_7'] = df['Processing_Time'].rolling(7).mean()


df.dropna(inplace=True)


X = df.drop(['Processing_Time'], axis=1)
y = df['Processing_Time']


X = X.select_dtypes(include=np.number)


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)


preds = model.predict(X_test)


r2 = r2_score(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
mae = mean_absolute_error(y_test, preds)

print(f"Test R-squared: {r2:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"MAE: {mae:.3f}")


coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

print("\nFeature Impact on Processing Time:")
print(coefficients.sort_values(by='Coefficient', ascending=False))


plt.figure(figsize=(8,5))
plt.plot(y_test.values, label='Actual')
plt.plot(preds, label='Predicted')
plt.title('Actual vs Predicted Processing Time')
plt.xlabel('Samples')
plt.ylabel('Processing Time')
plt.legend()
plt.show()