from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

#Paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "retail_store_inventory_data.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_PATH = PROCESSED_DIR / "processed_inventory.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# raw dataset
df = pd.read_csv(RAW_PATH)
print("Raw shape:", df.shape)
print("Columns:", list(df.columns))
print("Missing values before cleaning:\n", df.isnull().sum())

# Remove exact duplicate rows
df = df.drop_duplicates().copy()

# Parse Date and extract helpful time features
date_col = next((c for c in df.columns if "date" in c.lower()), None)
if date_col:
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    df["Month"] = df[date_col].dt.month
    df["DayOfWeek"] = df[date_col].dt.dayofweek

# Handle missing values (median for numbers, mode/Unknown for text)
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
if date_col and date_col in cat_cols:
    cat_cols.remove(date_col)

for col in num_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    if df[col].isnull().any():
        mode_val = df[col].mode()
        fill_val = mode_val[0] if not mode_val.empty else "Unknown"
        df[col] = df[col].fillna(fill_val)

# Create target: stockout_risk (1 = urgent stockout risk within <= 2 days of cover, 0 = healthy stock)
inv_col = next((c for c in df.columns if "inventory" in c.lower() or "stock" in c.lower()), None)
sold_col = next((c for c in df.columns if "sold" in c.lower() or "sales" in c.lower()), None)

if inv_col and sold_col:
    safe_sales = df[sold_col].clip(lower=1)
    days_of_cover = df[inv_col] / safe_sales
    df["Days_Of_Cover"] = days_of_cover.round(2)
    # Urgent risk: <= 2.0 days of stock remaining at current daily sales rate
    df["stockout_risk"] = (days_of_cover <= 2.0).astype(int)
else:
    raise ValueError("Could not automatically find inventory and units sold columns. Check column names!")
# Drop high-cardinality ID columns
id_cols = [c for c in df.columns if c.lower().endswith("id") and c != date_col]
df_model = df.drop(columns=id_cols + ([date_col] if date_col else []), errors="ignore")

# One-hot encode categorical columns into numeric columns
cat_to_encode = df_model.select_dtypes(include=["object", "category", "string"]).columns.tolist()
df_encoded = pd.get_dummies(df_model, columns=cat_to_encode, drop_first=True)

# Save processed dataset & visualisations
df_encoded.to_csv(PROCESSED_PATH, index=False)
print("Saved processed data to:", PROCESSED_PATH)
print("Processed shape:", df_encoded.shape)
print("Target distribution (stockout_risk):\n", df_encoded["stockout_risk"].value_counts())

# Basic EDA chart 1: Stockout risk count
plt.figure(figsize=(6, 4))
df_encoded["stockout_risk"].value_counts().plot(kind="bar")
plt.title("Stockout Risk Class Distribution (0 = Safe, 1 = At Risk)")
plt.xlabel("stockout_risk")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(PROCESSED_DIR / "eda_stockout_distribution.png")
plt.close()

# Basic EDA chart 2: Inventory level distribution
plt.figure(figsize=(6, 4))
df[inv_col].hist(bins=30)
plt.title(f"{inv_col} Distribution")
plt.xlabel(inv_col)
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(PROCESSED_DIR / "eda_inventory_distribution.png")
plt.close()