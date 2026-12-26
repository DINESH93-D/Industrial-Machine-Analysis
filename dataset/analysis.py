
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

