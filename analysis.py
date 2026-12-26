
import pandas as pd

# Load industrial machine dataset
df = pd.read_csv("dataset/ai4i2020.csv")

# Display first 5 records
print("FIRST 5 RECORDS")
print(df.head())

# Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Data Quality Analysis
print("\n--- DATA QUALITY ANALYSIS ---")

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

print("\nMACHINE FAILURE COUNT")
print(df["Machine failure"].value_counts())

# Data Quality Analysis
print("\n--- DATA QUALITY ANALYSIS ---")

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

print("\nMACHINE FAILURE COUNT")
print(df["Machine failure"].value_counts())

# Machine Type Analysis

print("\n--- MACHINE TYPE ANALYSIS ---")

print("\nTotal Machines by Type:")
print(df["Type"].value_counts())

print("\nFailure Count by Machine Type:")
print(df.groupby("Type")["Machine failure"].sum())

# Sensor Analysis

print("\n--- SENSOR ANALYSIS ---")

sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

print("\nAverage Sensor Readings:")
print(df[sensor_columns].mean().round(2))


# Failure vs No Failure Comparison

print("\n--- FAILURE VS NO FAILURE ANALYSIS ---")

comparison = df.groupby("Machine failure")[
    sensor_columns
].mean().round(2)

print(comparison)


# Failure Type Analysis

print("\n--- FAILURE TYPE ANALYSIS ---")

failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

print("\nFailure Type Counts:")

print(df[failure_columns].sum())

