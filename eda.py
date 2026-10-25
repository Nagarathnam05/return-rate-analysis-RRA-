import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Kaggle_Ecommerce Data.csv")
print(df.head())


# 1. Fill all NaN values with 0
df = df.fillna(0)

df["returned"] = (
    df["returned"].astype(str).str.strip().str.lower()
    .map({"yes": 1, "true": 1, "1": 1,
          "no": 0, "false": 0, "0": 0})
)

# 2. Identify unique return reasons
unique_reasons = df["return_reason"].unique()

print("Unique return reasons:", unique_reasons)
print("Number of unique return reasons:", len(unique_reasons))

# 3. Encode return reasons as 1, 2, 3, 4...
reason_mapping = {
    reason: i + 1
    for i, reason in enumerate(unique_reasons)
}

df["return_reason"] = df["return_reason"].map(reason_mapping)

print(df["return_reason"] )
# Display the mapping and encoded values
print("\nReturn reason mapping:")
print(reason_mapping)

print(df["return_reason"])

df["order_date"] = pd.to_datetime(
    df["order_date"], errors="coerce", dayfirst=True
)

df["request_date"] = pd.to_datetime(
    df["request_date"], errors="coerce", dayfirst=True
)

df.to_csv("updated_ecommerce_dataset.csv", index=False)

print("\nUpdated dataset saved successfully!")
print("\nUpdated dataset:")
print(df.head())
