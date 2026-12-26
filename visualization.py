import pandas as pd
import plotly.express as px

# Load dataset
df = pd.read_csv("dataset/ai4i2020.csv")

# Count machine failures
failure_counts = df["Machine failure"].value_counts().reset_index()

failure_counts.columns = ["Machine Status", "Count"]

failure_counts["Machine Status"] = failure_counts["Machine Status"].map({
    0: "No Failure",
    1: "Failure"
})

# Create interactive chart
fig = px.pie(
    failure_counts,
    names="Machine Status",
    values="Count",
    title="Machine Failure Distribution",
    hole=0.4
)

fig.show()

# Machine Type Failure Chart

type_failure = df.groupby("Type")["Machine failure"].sum().reset_index()

fig2 = px.bar(
    type_failure,
    x="Type",
    y="Machine failure",
    title="Machine Failures by Type",
    color="Type",
    text_auto=True
)

fig2.show()

# Sensor Comparison Chart

sensor_comparison = df.groupby("Machine failure")[
    ["Air temperature [K]", "Process temperature [K]",
     "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
].mean().reset_index()

sensor_comparison["Machine failure"] = sensor_comparison[
    "Machine failure"
].map({0: "No Failure", 1: "Failure"})

sensor_comparison = sensor_comparison.melt(
    id_vars="Machine failure",
    var_name="Sensor",
    value_name="Average Reading"
)

fig3 = px.bar(
    sensor_comparison,
    x="Sensor",
    y="Average Reading",
    color="Machine failure",
    barmode="group",
    title="Sensor Comparison: Failure vs No Failure"
)

fig3.show()