import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression


st.set_page_config(layout="wide")
st.title("🏭 Industrial Production Admin Dashboard")


df = pd.read_csv('production output.csv')


target = 'Processing_Time'


X = df.drop(columns=[target])
X = X.select_dtypes(include=np.number)
y = df[target]



if 'Scheduled_Start' in df.columns:
    df['Scheduled_Start'] = pd.to_datetime(df['Scheduled_Start'])
    
    start_date, end_date = st.sidebar.date_input(
        "Select Date Range",
        [df['Scheduled_Start'].min(), df['Scheduled_Start'].max()]
    )
    
    df = df[
        (df['Scheduled_Start'] >= pd.to_datetime(start_date)) &
        (df['Scheduled_Start'] <= pd.to_datetime(end_date))
    ]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
preds = model.predict(X_test)


r2 = model.score(X_test, y_test)

col1, col2, col3 = st.columns(3)
col1.metric("R² Score", f"{r2:.3f}")
col2.metric("Avg Production", f"{y.mean():.2f}")
col3.metric("Total Records", len(df))


st.subheader("📈 Production Trend")

fig1 = px.line(df, y=target, title="Production Over Time")
st.plotly_chart(fig1, use_container_width=True)


st.subheader("🎯 Actual vs Predicted")

fig2 = px.scatter(
    x=y_test,
    y=preds,
    labels={'x': 'Actual', 'y': 'Predicted'},
    title="Actual vs Predicted"
)
st.plotly_chart(fig2, use_container_width=True)


st.subheader("📊 Feature Coefficients")

coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

fig3 = px.bar(coef_df, x='Feature', y='Coefficient', title="Feature Impact")
st.plotly_chart(fig3, use_container_width=True)


st.subheader("⚠️ Residual Control Chart")

residuals = pd.Series(y_test.values - preds)

mean_res = residuals.mean()
std_res = residuals.std()

ucl = mean_res + 3 * std_res
lcl = mean_res - 3 * std_res

fig4 = px.line(y=residuals, title="Residuals Control Chart")
st.plotly_chart(fig4, use_container_width=True)


outliers = residuals[(residuals > ucl) | (residuals < lcl)]

st.warning(f"Out-of-control points detected: {len(outliers)}")


st.subheader("📤 Export Report")

csv = df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download CSV Report",
    data=csv,
    file_name="production_report.csv",
    mime="text/csv"
)