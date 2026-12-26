
import streamlit as st
import pandas as pd
import plotly.express as px
import pickle

# Page Configuration
st.set_page_config(
    page_title="Industrial Machine Analysis",
    page_icon="⚙️",
    layout="wide"
)

# Dashboard Styling
st.markdown("""
<style>
    .stApp {
        background-color: #101827;
        color: white;
    }

    [data-testid="stMetric"] {
        background-color: #1e293b;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    [data-testid="stMetricValue"] {
        color: #38bdf8;
    }

    h1, h2, h3 {
        color: #38bdf8;
    }

    section[data-testid="stSidebar"] {
        background-color: #1e293b;
    }
</style>
""", unsafe_allow_html=True)

# Load Dataset
df = pd.read_csv("dataset/ai4i2020.csv")

# Load Trained ML Model
with open("machine_failure_model.pkl", "rb") as file:
    model = pickle.load(file)

# Dashboard Title
st.title("⚙️ Industrial Machine Analysis")
st.write("Machine Performance & Predictive Maintenance Dashboard")

# Machine Type Filter
st.sidebar.header("Dashboard Filters")

machine_types = st.sidebar.multiselect(
    "Select Machine Type",
    options=sorted(df["Type"].unique()),
    default=sorted(df["Type"].unique())
)

filtered_df = df[df["Type"].isin(machine_types)]

# Dataset Overview
st.subheader("Dataset Overview")

total_records = len(filtered_df)
total_features = len(df.columns)
total_failures = int(filtered_df["Machine failure"].sum())

failure_rate = (
    (total_failures / total_records) * 100
    if total_records > 0 else 0
)

# KPI Cards
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Records", total_records)

with col2:
    st.metric("Total Features", total_features)

with col3:
    st.metric("Machine Failures", total_failures)

with col4:
    st.metric("Failure Rate", f"{failure_rate:.2f}%")

# Machine Failure Distribution
st.subheader("Machine Failure Distribution")

failure_counts = (
    filtered_df["Machine failure"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
    .rename_axis("Failure Status")
    .reset_index(name="Count")
)

failure_counts["Failure Status"] = failure_counts[
    "Failure Status"
].map({
    0: "No Failure",
    1: "Failure"
})

fig = px.pie(
    failure_counts,
    names="Failure Status",
    values="Count",
    title="Machine Failure vs No Failure",
    hole=0.5
)

st.plotly_chart(fig, use_container_width=True)

# Machine Type Failure Analysis
st.subheader("Machine Type Failure Analysis")

failure_by_type = (
    filtered_df[filtered_df["Machine failure"] == 1]
    .groupby("Type")
    .size()
    .reset_index(name="Failures")
)

fig2 = px.bar(
    failure_by_type,
    x="Type",
    y="Failures",
    color="Type",
    text="Failures",
    title="Failures by Machine Type",
    labels={
        "Type": "Machine Type",
        "Failures": "Number of Failures"
    }
)

st.plotly_chart(fig2, use_container_width=True)

# Failure Type Analysis
st.subheader("Failure Type Analysis")

failure_types = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
    "RNF": "Random Failure"
}

failure_type_counts = pd.DataFrame({
    "Failure Type": list(failure_types.values()),
    "Count": [
        int(filtered_df[column].sum())
        for column in failure_types.keys()
    ]
})

fig3 = px.bar(
    failure_type_counts,
    x="Failure Type",
    y="Count",
    color="Failure Type",
    text="Count",
    title="Machine Failure Categories"
)

st.plotly_chart(fig3, use_container_width=True)

# Sensor Analysis
st.subheader("Sensor Readings: Failure vs No Failure")

sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

sensor_comparison = (
    filtered_df.groupby("Machine failure")[sensor_columns]
    .mean()
    .reset_index()
)

sensor_comparison["Machine failure"] = (
    sensor_comparison["Machine failure"]
    .map({0: "No Failure", 1: "Failure"})
)

fig4 = px.bar(
    sensor_comparison,
    x="Machine failure",
    y=sensor_columns,
    barmode="group",
    title="Average Sensor Readings Comparison"
)

st.plotly_chart(fig4, use_container_width=True)

# Footer
st.divider()
st.caption(
    "Industrial Machine Analysis | Predictive Maintenance Project"
)

# ==================================================
# MACHINE FAILURE PREDICTION
# ==================================================

st.divider()
st.subheader("🤖 Machine Failure Prediction")

st.write("Enter the machine sensor readings below.")

# Temperature Section
st.markdown("### 🌡️ 1. Temperature Readings")

col1, col2 = st.columns(2)

with col1:
    air_temp = st.number_input(
        "Air Temperature (Kelvin - K)",
        min_value=250.0,
        max_value=350.0,
        value=300.0,
        help="Machine surrounding air temperature"
    )

with col2:
    process_temp = st.number_input(
        "Process Temperature (Kelvin - K)",
        min_value=250.0,
        max_value=400.0,
        value=310.0,
        help="Temperature inside the machine process"
    )

# Machine Operating Readings
st.markdown("### ⚙️ 2. Machine Operating Readings")

col3, col4 = st.columns(2)

with col3:
    rotational_speed = st.number_input(
        "Rotational Speed (RPM)",
        min_value=500,
        max_value=4000,
        value=1500,
        help="RPM means Revolutions Per Minute"
    )

with col4:
    torque = st.number_input(
        "Torque (Newton Metre - Nm)",
        min_value=0.0,
        max_value=100.0,
        value=40.0,
        help="Rotational force applied by the machine"
    )

# Tool Condition
st.markdown("### 🔧 3. Tool Condition")

tool_wear = st.number_input(
    "Tool Wear (Minutes)",
    min_value=0,
    max_value=300,
    value=100,
    help="Accumulated tool usage time in minutes"
)

# Prediction
st.divider()

if st.button(
    "🔍 Predict Machine Failure",
    use_container_width=True
):

    input_data = pd.DataFrame([[
        air_temp,
        process_temp,
        rotational_speed,
        torque,
        tool_wear
    ]], columns=sensor_columns)

    prediction = model.predict(input_data)[0]

    st.markdown("### 📊 Prediction Result")

    if prediction == 1:
        st.error("⚠️ Model Prediction: Machine Failure")
    else:
        st.success("✅ Model Prediction: No Machine Failure")

    st.caption(
        "Experimental ML prediction only. "
        "Not a real-time machine safety system."
    )
