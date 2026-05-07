import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Industrial Admin Dashboard", layout="wide")
st.title("🏭 Industrial Production Dashboard")

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("production output.csv")
df.columns = df.columns.str.strip().str.replace(" ", "_")

# =========================
# LOAD MODEL
# =========================
model_package = joblib.load("full_model.pkl")

model = model_package["model"]
features = list(model_package["features"])

# =========================
# TARGET (AUTO SAFE)
# =========================
target = "Processing_Time"

if target not in df.columns:
    st.error(f"Missing column: {target}")
    st.write(df.columns.tolist())
    st.stop()

# =========================
# PREP FEATURES
# =========================
X = df.drop(columns=[target])
X = pd.get_dummies(X, drop_first=True)
X = X.reindex(columns=features, fill_value=0)

# =========================
# PREDICTIONS
# =========================
y_actual = df[target].values
y_pred = model.predict(X)

# =========================
# KPI METRICS
# =========================
col1, col2, col3 = st.columns(3)

col1.metric("Avg Processing Time", f"{np.mean(y_actual):.2f}")
col2.metric("RMSE", f"{np.sqrt(np.mean((y_actual - y_pred)**2)):.2f}")
col3.metric("MAE", f"{np.mean(np.abs(y_actual - y_pred)):.2f}")

# =========================
# ACTUAL VS PREDICTED
# =========================
st.subheader("📊 Actual vs Predicted")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=y_actual,
    y=y_pred,
    mode="markers",
    name="Predictions"
))

fig.add_shape(
    type="line",
    x0=min(y_actual),
    y0=min(y_actual),
    x1=max(y_actual),
    y1=max(y_actual),
    line=dict(color="red", dash="dash")
)

st.plotly_chart(fig, use_container_width=True)

# =========================
# RESIDUAL CONTROL CHART
# =========================
st.subheader("⚠ Control Chart (Residuals)")

residuals = y_actual - y_pred
mean_r = np.mean(residuals)
std_r = np.std(residuals)

ucl = mean_r + 3 * std_r
lcl = mean_r - 3 * std_r

fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=list(range(len(residuals))),
    y=residuals,
    mode="lines+markers",
    name="Residuals"
))

fig2.add_hline(y=ucl, line_dash="dash", line_color="red")
fig2.add_hline(y=lcl, line_dash="dash", line_color="red")
fig2.add_hline(y=mean_r, line_color="green")

st.plotly_chart(fig2, use_container_width=True)

# =========================
# ANOMALY DETECTION
# =========================
outliers = np.where((residuals > ucl) | (residuals < lcl))[0]

if len(outliers) > 0:
    st.error(f"⚠ {len(outliers)} anomalies detected (process instability).")
else:
    st.success("✅ Process is stable.")

# =========================
# FEATURE IMPORTANCE
# =========================
st.subheader("📈 Feature Importance")

importance = model.feature_importances_

imp_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

st.bar_chart(imp_df.set_index("Feature"))                                                                                                                      