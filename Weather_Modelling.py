# weather_streamlit_app.py (modified)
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


# Load Dataset
# -----------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    if 'Formatted Date' in df.columns:
        df['Formatted Date'] = pd.to_datetime(df['Formatted Date'])
        # Extract useful time-based categorical features
        df['Month'] = df['Formatted Date'].dt.month.astype(str)
        df['DayOfWeek'] = df['Formatted Date'].dt.day_name()
        df.drop(columns=['Formatted Date'], inplace=True)
    expected_cols = ['Summary', 'Precip Type', 'Temperature (C)', 'Apparent Temperature (C)',
                     'Humidity', 'Wind Speed (km/h)', 'Wind Bearing (°)', 'Visibility (km)',
                     'Cloud Cover', 'Pressure (millibars)', 'Month', 'DayOfWeek']
    existing_cols = [col for col in expected_cols if col in df.columns]
    df = df[existing_cols]
    df.dropna(inplace=True)
    return df

uploaded_file = st.file_uploader("Upload your Szeged or Pune Weather CSV file", type=["csv"])
if uploaded_file:
    df = load_data(uploaded_file)
else:
    local_path = "C:\\Users\\DELL\\Desktop\\Pune_weather_2023_to_now.csv"
    try:
        df = load_data(local_path)
        st.info("Using local dataset file since no upload was provided.")
    except Exception as e:
        st.error("No dataset provided and local dataset couldn't be loaded. Upload a CSV file.")
        st.stop()

st.success("Dataset loaded successfully!")
st.dataframe(df.head())


# -----------------------------
# User controls for discretization and sampling
# -----------------------------
st.sidebar.header("Forecast Controls")
n_bins = st.sidebar.slider("Number of bins for discretization (numeric columns)", min_value=3, max_value=10, value=5)
forecast_days = st.sidebar.slider("Forecast days", 5, 30, 15)
random_seed = st.sidebar.number_input("Random seed (for sampling)", min_value=0, max_value=999999, value=42)
np.random.seed(int(random_seed))

# -----------------------------
# Preserve category label maps BEFORE encoding
# -----------------------------
category_label_maps = {}
if 'Precip Type' in df.columns:
    precip_categories = df['Precip Type'].astype('category')
    category_label_maps['Precip Type'] = dict(enumerate(precip_categories.cat.categories))
if 'Summary' in df.columns:
    summary_categories = df['Summary'].astype('category')
    category_label_maps['Summary'] = dict(enumerate(summary_categories.cat.categories))

# -----------------------------
# Data preprocessing & discretization
# -----------------------------
discretize_cols = ['Temperature (C)', 'Apparent Temperature (C)', 'Humidity', 'Wind Speed (km/h)',
                   'Visibility (km)', 'Cloud Cover', 'Pressure (millibars)']
existing_discretize_cols = [col for col in discretize_cols if col in df.columns]

discretizer = None
if existing_discretize_cols:
    discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
    # Fit to data and transform
    df[existing_discretize_cols] = discretizer.fit_transform(df[existing_discretize_cols])

# Encode categorical columns to integer codes (but keep mapping)
if 'Summary' in df.columns:
    df['Summary'] = df['Summary'].astype('category').cat.codes
if 'Precip Type' in df.columns:
    df['Precip Type'] = df['Precip Type'].astype('category').cat.codes

st.write("Data after discretization & encoding: (first 5 rows)")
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

if not edges:
    st.error("Not enough columns to build the stated Bayesian Network edges. At least temperature/humidity or precipitation should exist.")
    st.stop()

model = DiscreteBayesianNetwork(edges)
try:
    model.fit(df, estimator=MaximumLikelihoodEstimator)
except Exception as e:
    st.error(f"Error fitting Bayesian Network: {e}")
    st.stop()

st.write("Bayesian Network edges:", list(model.edges()))

# -----------------------------
# Forecast using inference (use posterior sampling for variety)
# -----------------------------
infer = VariableElimination(model)
st.markdown(f"### {forecast_days}-Day Weather Forecast (posterior sampling)")

# predict variables (only present ones)
predict_vars = []
if 'Summary' in df.columns:
    predict_vars.append('Summary')
if 'Precip Type' in df.columns:
    predict_vars.append('Precip Type')
if 'Temperature (C)' in df.columns:
    predict_vars.append('Temperature (C)')

results = []
prob_summary_rows = []  # will hold per-day probability summaries

# Helper: extract distribution names & probabilities robustly
def factor_to_named_probs(factor, var_name):
    """
    Accepts a pgmpy factor-like object and variable name.
    Attempts to extract state names and corresponding probabilities.
    Returns list of (state_name, prob).
    """
    # Newer pgmpy returns a dict-like object (DiscreteFactor) accessible as factor[var_name]
    try:
        # factor might be dict or DiscreteFactor
        if isinstance(factor, dict):
            fac = factor[var_name]
        else:
            fac = factor
        # Try to get state names mapping
        try:
            state_names = fac.state_names[var_name]
        except Exception:
            # fallback: assume integer states 0..n-1
            length = len(fac.values)
            state_names = list(range(length))
        probs = np.array(fac.values, dtype=float).flatten()
        # If state_names length mismatches, adjust
        if len(state_names) != len(probs):
            state_names = list(range(len(probs)))
        return list(zip(state_names, probs))
    except Exception as e:
        # Very robust fallback: if factor is an ndarray
        try:
            probs = np.array(factor, dtype=float).flatten()
            state_names = list(range(len(probs)))
            return list(zip(state_names, probs))
        except Exception:
            return []

# Forecast loop: each day get posterior distributions and then sample a state
for day in range(forecast_days):
    evidence = {}  # Here you could add previous-day samples as evidence to create temporal dependence
    day_result = {}
    day_prob_row = {'date': pd.Timestamp.today().normalize() + pd.Timedelta(days=day)}
    for var in predict_vars:
        # Query posterior distribution for this variable given evidence
        try:
            q = infer.query(variables=[var], evidence=evidence, show_progress=False)
            # q can be a dict or a Factor; extract named probs
            if isinstance(q, dict):
                fac = q[var]
            else:
                fac = q
            named_probs = factor_to_named_probs(q, var)
            if not named_probs:
                named_probs = factor_to_named_probs(fac, var)
        except Exception as e:
            # fallback to MAP if query fails
            try:
                map_q = infer.map_query(variables=[var], evidence=evidence)
                state = map_q[var]
                named_probs = [(state, 1.0)]
            except Exception:
                named_probs = []

        # Normalize just in case
        if named_probs:
            states, probs = zip(*named_probs)
            probs = np.array(probs, dtype=float)
            if probs.sum() == 0:
                probs = np.ones_like(probs) / len(probs)
            else:
                probs = probs / probs.sum()
            # sample one state according to posterior probabilities (introduces variety)
            chosen_state = np.random.choice(states, p=probs)
            day_result[var] = chosen_state

            # Store top probabilities (top 2) for display
            sorted_idx = np.argsort(-probs)
            top_info = []
            for idx in sorted_idx[:3]:
                top_info.append(f"{states[idx]}: {probs[idx]:.2f}")
            day_prob_row[var + '_probs'] = "; ".join(top_info)
        else:
            day_result[var] = None
            day_prob_row[var + '_probs'] = ""

    results.append(day_result)
    prob_summary_rows.append(day_prob_row)

# Format forecast DataFrame
forecast_df = pd.DataFrame(results)
forecast_df.index = pd.date_range(start=pd.Timestamp.today().normalize(), periods=forecast_days)

# -----------------------------
# Convert discretized temperature to readable ranges & build probability columns
# -----------------------------
if 'Temperature (C)' in df.columns and discretizer is not None:
    temp_col = 'Temperature (C)'
    try:
        temp_idx = existing_discretize_cols.index(temp_col)
        bin_edges = discretizer.bin_edges_[temp_idx]
    except ValueError:
        bin_edges = None

    def bin_to_range(value, edges):
        try:
            value = int(value)
            return f"{edges[value]:.1f}°C - {edges[value+1]:.1f}°C"
        except Exception:
            return str(value)

    if bin_edges is not None:
        forecast_df['Temperature Range'] = forecast_df[temp_col].apply(lambda x: bin_to_range(x, bin_edges))
    else:
        forecast_df['Temperature Range'] = forecast_df[temp_col].astype(str)

# -----------------------------
# Map Precipitation Type and Summary back to labels using preserved mappings
# -----------------------------
if 'Precip Type' in df.columns and 'Precip Type' in category_label_maps:
    precip_map = category_label_maps['Precip Type']
    # category_label_maps has mapping index -> category string; but codes created by pandas are same mapping
    forecast_df['Precipitation Type'] = forecast_df['Precip Type'].map(lambda x: precip_map.get(int(x), str(x)) if pd.notna(x) else "")
elif 'Precip Type' in df.columns:
    # fallback simple mapping
    forecast_df['Precipitation Type'] = forecast_df['Precip Type'].map(lambda x: str(x))

if 'Summary' in df.columns and 'Summary' in category_label_maps:
    summary_map = category_label_maps['Summary']
    forecast_df['Weather Condition'] = forecast_df['Summary'].map(lambda x: summary_map.get(int(x), str(x)) if pd.notna(x) else "")
elif 'Summary' in df.columns:
    forecast_df['Weather Condition'] = forecast_df['Summary'].map(lambda x: str(x))

# -----------------------------
# Build a probability summary DataFrame to show posterior-probabilities per day
# -----------------------------
prob_df = pd.DataFrame(prob_summary_rows)
prob_df.set_index('date', inplace=True)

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

st.subheader("Forecast (sampled from posteriors)")
st.write(forecast_df[display_cols])

st.subheader("Posterior probability highlights (top states per variable for each day)")
st.write(prob_df)

# -----------------------------
# Visualization using Plotly (improved)
# -----------------------------
fig = go.Figure()

if 'Temperature Range' in forecast_df.columns:
    # For visualization, extract lower bound of temperature range if possible
    def extract_lower(temp_range):
        try:
            return float(temp_range.split('°C')[0])
        except Exception:
            try:
                return float(temp_range)
            except Exception:
                return np.nan
    temp_vals = forecast_df['Temperature Range'].apply(extract_lower)
    fig.add_trace(go.Bar(
        x=forecast_df.index,
        y=temp_vals,
        name='Temperature (°C lower bound)',
    ))

if 'Precipitation Type' in forecast_df.columns:
    # encode precipitation categories to small integers for plotting height
    unique_precips = forecast_df['Precipitation Type'].astype('category')
    precip_codes = unique_precips.cat.codes
    fig.add_trace(go.Bar(
        x=forecast_df.index,
        y=precip_codes,
        name='Precipitation Type (encoded)'
    ))

fig.update_layout(
    barmode='group',
    title=f"{forecast_days}-Day Weather Forecast Visualization (sampled)",
    xaxis_title="Date",
    yaxis_title="Temperature / Precipitation (encoded)",
    legend_title="Parameters",
    height=450
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Optional: show details for a selected day
# -----------------------------
st.subheader("Inspect a day's full posterior details")
selected_date = st.date_input("Select date to inspect", value=pd.Timestamp.today().date(), min_value=pd.Timestamp.today().date(), max_value=(pd.Timestamp.today().date() + pd.Timedelta(days=forecast_days-1)))
if selected_date:
    d_index = (selected_date - pd.Timestamp.today().normalize().date()).days
    if 0 <= d_index < len(prob_summary_rows):
        st.write("Date:", selected_date)
        # Show the full posterior distributions for each predicted variable
        for var in predict_vars:
            try:
                q = infer.query(variables=[var], evidence={}, show_progress=False)
            except Exception:
                q = None
            st.write(f"Variable: {var}")
            if q is not None:
                named_probs = factor_to_named_probs(q, var)
                # Map names back to readable labels when possible
                display_list = []
                for name, p in named_probs:
                    label = name
                    if var in category_label_maps:
                        label = category_label_maps[var].get(int(name), name)
                    elif var == 'Temperature (C)' and discretizer is not None and bin_edges is not None:
                        label = bin_to_range(name, bin_edges)
                    display_list.append((label, float(p)))
                # present as dataframe sorted by prob desc
                if display_list:
                    dd = pd.DataFrame(display_list, columns=['State', 'Probability']).sort_values('Probability', ascending=False).reset_index(drop=True)
                    st.dataframe(dd)
                else:
                    st.write("No posterior available.")
            else:
                st.write("Query failed for this variable.")
    else:
        st.write("Selected date is out of forecast range.")

st.info("Notes: The app now samples from posterior distributions each day, so you'll see variation between days. Posterior highlights show top probable states for each variable — use them to interpret how confident the model is (e.g., P(Rain)=0.7).")
