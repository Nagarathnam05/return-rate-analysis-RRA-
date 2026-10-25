import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the preprocessed dataset
df = pd.read_csv("updated_ecommerce_dataset.csv")

# Separate returned orders
returned_df = df[df["returned"] == 1].copy()

# 1. Overall return rate
total_orders = df["order_id"].nunique()
returned_orders = returned_df["order_id"].nunique()

return_rate = (
    returned_orders / total_orders * 100
    if total_orders > 0 else 0
)

print("\n1. Overall Return Rate")
print(f"Total orders: {total_orders}")
print(f"Returned orders: {returned_orders}")
print(f"Return rate: {return_rate:.2f}%")


# 2. Total sales value of returned orders
returned_sales = returned_df.drop_duplicates("order_id")

print("\n2. Total Sales Value of Returned Orders")
print(returned_sales["total_amount"].sum())



# 3. Return rate by category
category_orders = df.drop_duplicates(["order_id", "category"])

category_analysis = category_orders.groupby("category").agg(
    total_orders=("order_id", "nunique"),
    returned_orders=("returned", "sum")
)

category_analysis["return_rate"] = (
    category_analysis["returned_orders"]
    / category_analysis["total_orders"].replace(0, float("nan"))
    * 100
)

print("\n3. Return Rate by Category")
print(category_analysis.sort_values("return_rate", ascending=False))

category_analysis["return_rate"].sort_values().plot(
    kind="barh", figsize=(8, 5)
)


category_analysis["return_rate"].sort_values().plot(
    kind="barh", figsize=(8, 5)
)
plt.xlabel("Return Rate (%)")
plt.title("Return Rate by Category")
plt.tight_layout()
plt.show()

# 4. Returned sales value by category
category_sales = (
    returned_df.drop_duplicates(["order_id", "category"])
    .groupby("category")["total_amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\n4. Returned Sales Value by Category")
print(category_sales)

category_sales.plot(kind="bar", figsize=(8, 5))
plt.ylabel("Returned Sales Value")
plt.title("Returned Sales Value by Category")
plt.tight_layout()
plt.show()

# 5. Most common return reasons
reason_data = returned_df[returned_df["return_reason"] != 0]

reason_counts = reason_data["return_reason"].value_counts()

print("\n5. Most Common Return Reasons")
print(reason_counts)


# 6. Categories with most returns for each reason
category_reason = pd.crosstab(
    reason_data["return_reason"],
    reason_data["category"]
)

print("\n6. Returns by Reason and Category")
print(category_reason)

if not category_reason.empty:
    print("\nTop category for each reason:")
    print(category_reason.idxmax(axis=1))

# 7. Products most returned for the same reason
product_reason = (
    reason_data.groupby(["product_id", "return_reason"])
    .size()
    .reset_index(name="return_count")
    .sort_values("return_count", ascending=False)
)

print("\n7. Products Most Returned for the Same Reason")
print(product_reason.head(10))

# 8. Return rate by customer age group
df["age_group"] = pd.cut(
    df["customer_age"],
    bins=[0, 20, 30, 40, 50, 60, float("inf")],
    labels=["Under 21", "21-30", "31-40",
            "41-50", "51-60", "Above 60"]
)

age_analysis = df.groupby("age_group", observed=False).agg(
    total_orders=("order_id", "nunique"),
    returned_orders=("returned", "sum")
)

age_analysis["return_rate"] = (
    age_analysis["returned_orders"]
    / age_analysis["total_orders"].replace(0, float("nan"))
    * 100
)

print("\n8. Return Rate by Age Group")
print(age_analysis.sort_values("return_rate", ascending=False))

# 9. Low profit margin with high return rate
category_profit = df.groupby("category").agg(
    average_profit_margin=("profit_margin", "mean")
)

category_profit = category_profit.join(
    category_analysis[["return_rate"]]
)

risky_categories = category_profit[
    (category_profit["average_profit_margin"] < df["profit_margin"].mean())
    & (category_profit["return_rate"] > return_rate)
]

print("\n9. Low-Margin Categories with High Return Rates")
print(risky_categories)


sns.scatterplot(
    data=category_profit,
    x="average_profit_margin",
    y="return_rate",
    hue=category_profit.index,
    s=120
)
plt.title("Profit Margin vs Return Rate")
plt.tight_layout()
plt.show()


# 10. Estimated profit associated with returned orders
# Assumption: profit_margin is a percentage
returned_profit = returned_df.drop_duplicates("order_id").copy()

returned_profit["estimated_profit"] = (
    returned_profit["total_amount"]
    * returned_profit["profit_margin"] / 100
)

print("\n10. Estimated Profit Associated with Returned Orders")
print(returned_profit["estimated_profit"].sum())
