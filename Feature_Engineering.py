import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler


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


plt.plot(df['Processing_Time'])
plt.title('Processing Time')
plt.xlabel('Index')
plt.ylabel('Processing Time')
plt.show()