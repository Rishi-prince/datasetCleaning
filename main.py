import pandas as pd
import numpy as np
from scipy.stats import zscore
import matplotlib.pyplot as plt

# ============================================================
# 1. LOAD ORIGINAL DATA
# ============================================================
df_raw = pd.read_csv("big_cricket_dataset_with_duplicates.csv")

print("\n===== BEFORE CLEANING =====")
print(f"Shape: {df_raw.shape}")
print("\nMissing Values:\n", df_raw.isnull().sum())
print("\nSample Rows:\n", df_raw.head())

df = df_raw.copy()

# ============================================================
# 2. STANDARDIZE COLUMN NAMES
# ============================================================
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# ============================================================
# 3. HANDLE NUMERIC + CATEGORICAL
# ============================================================
num_cols = df.select_dtypes(include=['float64','int64']).columns.tolist()
cat_cols = df.select_dtypes(include=['object']).columns.tolist()


# ============================================================
# 4. HANDLE MISSING VALUES
# ============================================================
df[num_cols] = df[num_cols].fillna(df[num_cols].median())
df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

# ============================================================
# 5. REMOVE DUPLICATES
# ============================================================
duplicate_count = df.duplicated().sum()
df = df.drop_duplicates()

# ============================================================
# 6. REMOVE OUTLIERS
# ============================================================
outlier_cols = ["runs","balls","strikerate"]
z_scores = np.abs(zscore(df[outlier_cols]))
df = df[(z_scores < 3).all(axis=1)]

# ============================================================
# 7. AFTER CLEANING REPORT
# ============================================================
print("\n===== AFTER CLEANING =====")
print(f"Shape: {df.shape}")
print(f"Duplicates Removed: {duplicate_count}")
print("\nMissing Values:\n", df.isnull().sum())
# ============================================================
# 8. SIMPLE REQUIRED GRAPHS (ONLY IMPORTANT ONES)
# ============================================================

# Runs Distribution
plt.figure(figsize=(7,4))
plt.hist(df['runs'], bins=25, color='skyblue')
plt.title("Runs Distribution")
plt.xlabel("Runs")
plt.ylabel("Frequency")
plt.savefig("runs_distribution.png")
plt.close()

# Strike Rate Distribution
plt.figure(figsize=(7,4))
plt.hist(df['strikerate'], bins=25, color='lightgreen')
plt.title("Strike Rate Distribution")
plt.xlabel("Strike Rate")
plt.ylabel("Frequency")
plt.savefig("strike_rate_distribution.png")
plt.close()

# Team Counts
plt.figure(figsize=(7,4))
df['team'].value_counts().plot(kind='bar', color='orange')
plt.title("Team Count")
plt.xlabel("Team")
plt.ylabel("Number of Players")
plt.savefig("team_count.png")
plt.close()

print("\nGraphs Saved: runs_distribution.png, strike_rate_distribution.png, team_count.png")
