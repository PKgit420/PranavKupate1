# weather_streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination
from sklearn.preprocessing import KBinsDiscretizer
import plotly.graph_objects as go

# -----------------------------
# Streamlit setup
# -----------------------------
st.set_page_config(page_title="Bayesian Weather Forecast", layout="wide")
st.title("Weather Prediction using Bayesian Networks")
st.markdown("Forecasting precipitation, temperature range, and weather conditions for the next 15 days.")

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    if 'Formatted Date' in df.columns:
        df['Formatted Date'] = pd.to_datetime(df['Formatted Date'])
    # Keep only existing columns
    expected_cols = ['Formatted Date', 'Summary', 'Precip Type', 'Temperature (C)', 'Apparent Temperature (C)',
                     'Humidity', 'Wind Speed (km/h)', 'Wind Bearing (°)', 'Visibility (km)',
                     'Cloud Cover', 'Pressure (millibars)']
    existing_cols = [col for col in expected_cols if col in df.columns]
    df = df[existing_cols]
    df.dropna(inplace=True)
    return df

uploaded_file = st.file_uploader("Upload your Szeged Weather CSV file", type=["csv"])
if uploaded_file:
    df = load_data(uploaded_file)
else:
    local_path = "C:\\Users\\DELL\\Desktop\\SzegedWeather.csv"
    df = load_data(local_path)
    st.info("Using local dataset file since no upload was provided.")

st.success("Dataset loaded successfully!")
st.dataframe(df.head())

# -----------------------------
# Data preprocessing
# -----------------------------
discretize_cols = ['Temperature (C)', 'Apparent Temperature (C)', 'Humidity', 'Wind Speed (km/h)',
                   'Visibility (km)', 'Cloud Cover', 'Pressure (millibars)']
existing_discretize_cols = [col for col in discretize_cols if col in df.columns]

if existing_discretize_cols:
    discretizer = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
    df[existing_discretize_cols] = discretizer.fit_transform(df[existing_discretize_cols])

if 'Summary' in df.columns:
    df['Summary'] = df['Summary'].astype('category').cat.codes
if 'Precip Type' in df.columns:
    df['Precip Type'] = df['Precip Type'].astype('category').cat.codes

st.write("Data after discretization & encoding:")
st.dataframe(df.head())

# -----------------------------
# Build Bayesian Network (manual structure)
# -----------------------------
st.markdown("### Building Bayesian Network (manual structure)")
edges = []
if 'Temperature (C)' in df.columns and 'Humidity' in df.columns:
    edges.append(('Temperature (C)', 'Humidity'))
if 'Temperature (C)' in df.columns and 'Summary' in df.columns:
    edges.append(('Temperature (C)', 'Summary'))
if 'Humidity' in df.columns and 'Precip Type' in df.columns:
    edges.append(('Humidity', 'Precip Type'))

model = DiscreteBayesianNetwork(edges)
model.fit(df, estimator=MaximumLikelihoodEstimator)
st.write("Bayesian Network edges:", model.edges())

# -----------------------------
# Forecast using inference
# -----------------------------
infer = VariableElimination(model)
st.markdown("### 15-Day Weather Forecast")

forecast_days = 15
results = []

predict_vars = []
if 'Summary' in df.columns:
    predict_vars.append('Summary')
if 'Precip Type' in df.columns:
    predict_vars.append('Precip Type')
if 'Temperature (C)' in df.columns:
    predict_vars.append('Temperature (C)')

for i in range(forecast_days):
    evidence = {}  # Can include previous day features if desired
    q = infer.map_query(variables=predict_vars, evidence=evidence)
    results.append(q)

forecast_df = pd.DataFrame(results)
forecast_df.index = pd.date_range(start=pd.Timestamp.today(), periods=forecast_days)

# -----------------------------
# Convert discretized temperature to readable ranges
# -----------------------------
if 'Temperature (C)' in df.columns:
    temp_col = 'Temperature (C)'
    bin_edges = discretizer.bin_edges_[existing_discretize_cols.index(temp_col)]
    def bin_to_range(value, edges):
        value = int(value)
        return f"{edges[value]:.1f}°C - {edges[value+1]:.1f}°C"
    forecast_df['Temperature Range'] = forecast_df[temp_col].apply(lambda x: bin_to_range(x, bin_edges))

# -----------------------------
# Map Precipitation Type back to labels
# -----------------------------
if 'Precip Type' in df.columns:
    precip_map = {0: 'rain', 1: 'snow'}
    forecast_df['Precipitation Type'] = forecast_df['Precip Type'].map(precip_map)

# -----------------------------
# Map Summary / Weather Condition back to original labels
# -----------------------------
if 'Summary' in df.columns:
    summary_categories = list(df['Summary'].astype('category').cat.categories)
    forecast_df['Weather Condition'] = forecast_df['Summary'].map(lambda x: summary_categories[int(x)])

# -----------------------------
# Select final columns to display
# -----------------------------
display_cols = []
if 'Temperature Range' in forecast_df.columns:
    display_cols.append('Temperature Range')
if 'Precipitation Type' in forecast_df.columns:
    display_cols.append('Precipitation Type')
if 'Weather Condition' in forecast_df.columns:
    display_cols.append('Weather Condition')

st.write(forecast_df[display_cols])

# -----------------------------
# Visualization using Plotly
# -----------------------------
fig = go.Figure()

if 'Temperature Range' in forecast_df.columns:
    # Take lower bound of temperature range for visualization
    temp_vals = forecast_df['Temperature Range'].apply(lambda x: float(x.split('°C')[0]))
    fig.add_trace(go.Bar(
        x=forecast_df.index,
        y=temp_vals,
        name='Temperature (°C)',
        marker_color='skyblue'
    ))

if 'Precipitation Type' in forecast_df.columns:
    # Encode precipitation for visualization
    precip_numeric = forecast_df['Precipitation Type'].map({'rain':1, 'snow':2})
    fig.add_trace(go.Bar(
        x=forecast_df.index,
        y=precip_numeric,
        name='Precipitation Type',
        marker_color='navy'
    ))

fig.update_layout(
    barmode='group',
    title="15-Day Weather Forecast Visualization",
    xaxis_title="Date",
    yaxis_title="Temperature / Precipitation",
    legend_title="Parameters"
)

st.plotly_chart(fig, use_container_width=True)
