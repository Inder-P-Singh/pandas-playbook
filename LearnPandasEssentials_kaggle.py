# %% [markdown]
# # Pandas Playbook — Reproducible Data Foundations for AI & Enterprise Workflows
# **Author:** Inder P. Singh | **Repository:** `https://github.com/Inder-P-Singh/pandas-playbook`
#
# ### What This Playbook Covers
# This consolidated, self-contained notebook brings together four core **Pandas** workflows designed for data analysts, ML engineers, and AI builders:
# 1. **Quickstart & Basic Operations:** Loading tabular data, inspecting schemas/dtypes, selecting columns and slices (`.loc` / `.iloc`), conditional filtering, and exporting reports.
# 2. **Data Cleaning & Data Types:** Detecting missing values, applying imputation vs. row filtering, enforcing nullable dtypes (`Int64`), parsing dates, deduplicating records, and optimizing memory with `category` dtypes.
# 3. **Groupby, Merge & Pivot Tables:** Aggregating metrics by region/segment, joining sales and customer datasets (`left` and `inner` joins), building `pivot_table` summaries, and generating visual summaries.
# 4. **Time Series Analysis & Resampling:** Indexing timestamps, resampling into monthly series, computing rolling averages, and exporting time-series reports and charts.
#
# ### Why This Matters for Fourth Industrial Revolution (4IR) & AI Workflows
# In Agentic AI systems, downstream models, RAG/analytics pipelines, and automated decisions are only as reliable as the structured data feeding them. Clean schemas, explicit data types, deduplication, and reproducible transformations establish **data grounding and reliability** at the foundation—before analytics or AI agents act on the data.
#
# *Note: To run in under 15 minutes on Kaggle with zero external path issues, this script embeds the small sample `sales` and `customers` datasets directly in code and writes all outputs cleanly to `/kaggle/working/outputs` (or `./outputs` when run locally outside Kaggle).*

# %%
import io
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Use /kaggle/working/outputs on Kaggle, and ./outputs when running locally
BASE_OUT_DIR = "/kaggle/working/outputs" if os.path.exists("/kaggle/working") else "outputs"
os.makedirs(BASE_OUT_DIR, exist_ok=True)

SALES_CSV_DATA = """order_id,customer_id,order_date,product,category,amount,region
1000,105,2026-08-25,Monitor,Electronics,262.19,East
1001,114,2026-01-23,Mouse,Peripherals,231.83,South
1002,112,2026-07-28,Monitor,Electronics,163.78,North
1003,113,2026-06-25,Laptop,Electronics,283.47,South
1004,116,2026-01-08,Monitor,Electronics,73.1,West
1005,107,2026-08-28,Keyboard,Peripherals,103.88,North
1006,128,2026-11-20,Headphones,Accessories,123.63,South
1007,113,2026-06-03,Monitor,Electronics,119.29,West
1008,124,2026-05-18,Keyboard,Peripherals,105.74,West
1009,103,2026-06-19,Monitor,Electronics,232.06,East
1010,128,2026-07-26,Webcam,Peripherals,253.29,Central
1011,105,2026-08-01,Headphones,Accessories,271.69,East
1012,116,2026-01-28,Speaker,Electronics,95.45,South
1013,115,2026-10-18,Keyboard,Peripherals,151.52,Central
1014,105,2026-04-18,Speaker,Electronics,99.99,East
1015,123,2026-01-08,Mouse,Peripherals,166.44,East
1016,110,2026-11-20,Laptop,Electronics,195.96,East
1017,103,2026-03-01,Keyboard,Peripherals,174.45,North
1018,103,2026-06-05,Monitor,Electronics,186.72,East
1019,108,2026-10-21,Headphones,Accessories,185.35,North
1020,119,2026-04-20,Webcam,Peripherals,165.73,South
1021,117,2026-01-08,Monitor,Electronics,68.95,Central
1022,126,2026-07-07,Mouse,Peripherals,239.38,South
1023,121,2026-06-24,Keyboard,Peripherals,170.83,North
1024,103,2026-05-23,Laptop,Electronics,236.4,North
1025,121,2026-05-11,Mouse,Peripherals,112.56,West
1026,119,2026-06-14,Webcam,Peripherals,111.41,East
1027,102,2026-01-13,Headphones,Accessories,94.97,Central
1028,111,2026-04-15,Laptop,Electronics,83.9,West
1029,114,2026-11-28,Speaker,Electronics,135.25,North
1030,111,2026-07-23,Keyboard,Peripherals,81.1,West
1031,104,2026-03-24,Monitor,Electronics,71.22,North
1032,106,2026-04-03,Webcam,Peripherals,95.03,Central
1033,127,2026-07-16,Headphones,Accessories,102.77,South
1034,124,2026-07-15,Mouse,Peripherals,151.72,East
1035,116,2026-07-15,Laptop,Electronics,158.45,Central
1036,114,2026-04-14,Webcam,Peripherals,90.49,East
1037,125,2026-04-10,Keyboard,Peripherals,102.73,South
1038,107,2026-09-02,Headphones,Accessories,142.11,North
1039,124,2026-07-27,Monitor,Electronics,167.43,East
1040,113,2026-10-18,Speaker,Electronics,114.77,West
1041,123,2026-01-05,Laptop,Electronics,238.16,South
1042,128,2026-05-29,Mouse,Peripherals,272.93,Central
1043,125,2026-02-09,Headphones,Accessories,114.77,West
1044,118,2026-08-25,Monitor,Electronics,262.19,West
1045,108,2026-09-28,Headphones,Accessories,114.77,West
1046,120,2026-05-18,Monitor,Electronics,262.19,West
1047,122,2026-12-14,Monitor,Electronics,262.19,West
1048,109,2026-03-26,Monitor,Electronics,262.19,West
1049,118,2026-02-17,Monitor,Electronics,262.19,West
1050,105,2026-08-25,Monitor,Electronics,262.19,East
1051,114,2026-01-23,Mouse,Peripherals,231.83,South
1052,112,2026-07-28,Monitor,Electronics,163.78,North
1053,113,2026-06-25,Laptop,Electronics,283.47,South
1054,116,2026-01-08,Monitor,Electronics,73.1,West
"""

CUSTOMERS_CSV_DATA = """customer_id,name,signup_date,segment
101,Customer 101,2025-01-01,Retail
102,Customer 102,2026-05-16,SMB
103,Customer 103,2026-12-24,SMB
104,Customer 104,2026-04-18,Retail
105,Customer 105,2026-02-23,Retail
106,Customer 106,2026-06-25,Enterprise
107,Customer 107,2026-01-13,Retail
108,Customer 108,2026-04-20,SMB
109,Customer 109,2026-05-24,Retail
110,Customer 110,2026-03-24,Enterprise
111,Customer 111,2026-07-28,Retail
112,Customer 112,2026-03-10,Retail
113,Customer 113,2026-06-03,SMB
104,Customer 114,2026-09-08,Retail
115,Customer 115,2026-07-02,SMB
116,Customer 116,2026-05-09,Retail
117,Customer 117,2026-05-15,Education
118,Customer 118,2026-10-18,SMB
119,Customer 119,2026-05-17,Retail
120,Customer 120,2026-09-17,Enterprise
121,Customer 121,2026-08-07,Retail
122,Customer 122,2026-04-21,SMB
123,Customer 123,2026-01-01,Retail
124,Customer 124,2026-06-12,SMB
105,Customer 105,2026-02-23,Retail
125,Customer 125,2026-04-03,Retail
"""


def load_sales_df() -> pd.DataFrame:
    return pd.read_csv(io.StringIO(SALES_CSV_DATA), dtype={"customer_id": "Int64"})


def load_customers_df() -> pd.DataFrame:
    return pd.read_csv(io.StringIO(CUSTOMERS_CSV_DATA), dtype={"customer_id": "Int64"})


print("Output directory:", BASE_OUT_DIR)
print("Pandas version:", pd.__version__)
print("Numpy version:", np.__version__)

# %% [markdown]
# ## Module 1: Quickstart — Basic Operations
# Covers data loading, inspection, column selection, index/label slicing (`.loc` and `.iloc`), conditional filtering, and saving a filtered report.

# %%
sales_df = load_sales_df()

print("\n--- DataFrame Head ---")
print(sales_df.head())

print("\n--- DataFrame dtypes ---")
print(sales_df.dtypes)

print("\nSingle column 'amount' (head):")
print(sales_df["amount"].head())

print("\nFirst 3 rows using .loc:")
print(sales_df.loc[0:2])

print("\nRows at index positions 0, 2, 4 using .iloc:")
print(sales_df.iloc[[0, 2, 4]])

high_value_orders = sales_df[sales_df["amount"] > 100]
electronics_north_orders = sales_df[
    (sales_df["category"] == "Electronics") & (sales_df["region"] == "North")
]

quick_report_path = os.path.join(BASE_OUT_DIR, "quick_report.csv")
high_value_orders.to_csv(quick_report_path, index=False)

verification_01 = {
    "module": "01_quickstart_basic",
    "sales_rows": len(sales_df),
    "high_value_rows": len(high_value_orders),
    "electronics_north_rows": len(electronics_north_orders),
    "quick_report_exists": os.path.exists(quick_report_path),
}
with open(os.path.join(BASE_OUT_DIR, "verification_01_quickstart_basic.json"), "w") as f:
    json.dump(verification_01, f, indent=2)

print("\nQUICKSTART_OK")
print(json.dumps(verification_01, indent=2))

# %% [markdown]
# ## Module 2: Cleaning & Data Types
# Covers missing-value inspection, median/mode imputation, dropping missing key identifiers, nullable `Int64` and `datetime64` conversions, deduplication, and memory optimization using `category` dtypes.

# %%
clean_sales = load_sales_df()

print("\nMissing values per column before cleaning:")
print(clean_sales.isna().sum())

median_amount = clean_sales["amount"].median()
clean_sales["amount"] = clean_sales["amount"].fillna(median_amount).astype(float)

clean_sales = clean_sales.dropna(subset=["customer_id"]).copy()
mode_region = clean_sales["region"].mode()[0]
clean_sales["region"] = clean_sales["region"].fillna(mode_region)
clean_sales["customer_id"] = clean_sales["customer_id"].astype("Int64")
clean_sales["order_date"] = pd.to_datetime(clean_sales["order_date"])

dup_count = int(clean_sales.duplicated().sum())
clean_sales = clean_sales.drop_duplicates().reset_index(drop=True)

for col in ["product", "category", "region"]:
    if col in clean_sales.columns and clean_sales[col].dtype == "object":
        clean_sales[col] = clean_sales[col].astype("category")

cleaned_sales_path = os.path.join(BASE_OUT_DIR, "cleaned_sales.csv")
clean_sales.to_csv(cleaned_sales_path, index=False)

verification_02 = {
    "module": "02_cleaning_and_dtypes",
    "final_rows": len(clean_sales),
    "duplicates_removed": dup_count,
    "nulls_in_amount": int(clean_sales["amount"].isna().sum()),
    "customer_id_dtype": str(clean_sales["customer_id"].dtype),
    "cleaned_sales_exists": os.path.exists(cleaned_sales_path),
}
with open(os.path.join(BASE_OUT_DIR, "verification_02_cleaning_and_dtypes.json"), "w") as f:
    json.dump(verification_02, f, indent=2)

print("\nCLEANING_AND_DTYPES_OK")
print(json.dumps(verification_02, indent=2))

# %% [markdown]
# ## Module 3: Groupby, Merge & Pivot Tables
# Covers regional aggregations, left and inner joins with customer metadata, `pivot_table` reshaping across regions and categories, and chart generation.

# %%
customers_df = load_customers_df()

region_summary = (
    clean_sales.groupby("region", observed=False)
    .agg(total_sales=("amount", "sum"), order_count=("order_id", "count"))
    .reset_index()
)

merged_left = pd.merge(
    clean_sales,
    customers_df,
    on="customer_id",
    how="left",
    suffixes=("_sales", "_cust"),
)

merged_inner = pd.merge(
    clean_sales,
    customers_df,
    on="customer_id",
    how="inner",
    suffixes=("_sales", "_cust"),
)

inner_csv_path = os.path.join(BASE_OUT_DIR, "sales_customer_merged_inner.csv")
merged_inner.to_csv(inner_csv_path, index=False)

category_region_sales = pd.pivot_table(
    merged_left,
    index="region",
    columns="category",
    values="amount",
    aggfunc="sum",
    fill_value=0,
    observed=False,
)

plt.figure(figsize=(9, 5))
sns.barplot(x="region", y="total_sales", data=region_summary)
plt.title("Total Sales by Region")
plt.xlabel("Region")
plt.ylabel("Total Sales Amount")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
agg_plot_path = os.path.join(BASE_OUT_DIR, "aggregated_plot.png")
plt.savefig(agg_plot_path)
plt.close()

verification_03 = {
    "module": "03_groupby_merge_pivot",
    "region_summary_rows": len(region_summary),
    "merged_left_rows": len(merged_left),
    "merged_inner_rows": len(merged_inner),
    "pivot_table_shape": list(category_region_sales.shape),
    "aggregated_plot_exists": os.path.exists(agg_plot_path),
}
with open(os.path.join(BASE_OUT_DIR, "verification_03_groupby_merge_pivot.json"), "w") as f:
    json.dump(verification_03, f, indent=2)

print("\nGROUPBY_MERGE_PIVOT_OK")
print(json.dumps(verification_03, indent=2))

# %% [markdown]
# ## Module 4: Time Series Analysis & Resampling
# Covers datetime indexing, monthly resampling, 3-month rolling window averages, time-series plots, and CSV export.

# %%
sales_ts = clean_sales.set_index("order_date").sort_index()
monthly_sales = sales_ts["amount"].resample("M").sum().fillna(0)
rolling_mean_3m = monthly_sales.rolling(window=3).mean()

monthly_plot_path = os.path.join(BASE_OUT_DIR, "monthly_sales_plot.png")
plt.figure(figsize=(10, 5))
monthly_sales.plot(title="Monthly Total Sales", marker="o", linestyle="-")
plt.xlabel("Date")
plt.ylabel("Total Sales Amount")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(monthly_plot_path)
plt.close()

rolling_plot_path = os.path.join(BASE_OUT_DIR, "rolling_mean_plot.png")
plt.figure(figsize=(10, 5))
monthly_sales.plot(label="Monthly Sales", alpha=0.7)
rolling_mean_3m.plot(label="3-Month Rolling Mean", linestyle="--", linewidth=2)
plt.title("Monthly Sales vs. 3-Month Rolling Mean")
plt.xlabel("Date")
plt.ylabel("Amount")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(rolling_plot_path)
plt.close()

ts_report_path = os.path.join(BASE_OUT_DIR, "time_series_report.csv")
monthly_sales.reset_index().to_csv(ts_report_path, index=False)

verification_04 = {
    "module": "04_time_series_and_resample",
    "sales_ts_rows": len(sales_ts),
    "monthly_sales_periods": len(monthly_sales),
    "time_series_report_exists": os.path.exists(ts_report_path),
    "monthly_sales_plot_exists": os.path.exists(monthly_plot_path),
    "rolling_mean_plot_exists": os.path.exists(rolling_plot_path),
}
with open(os.path.join(BASE_OUT_DIR, "verification_04_time_series_and_resample.json"), "w") as f:
    json.dump(verification_04, f, indent=2)

print("\nTIME_SERIES_OK")
print(json.dumps(verification_04, indent=2))
