import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/retail_sales_raw_dataset.csv")
df.columns = df.columns.str.strip()

print("Column Names:", df.columns.tolist())

# Display first 5 rows
print(df.head())

#dataset information
print("\ndataset information:")
print(df.info())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Handle missing values

df["City"] = df["City"].fillna("Unknown")

# Standardize categorical values

df["Product Name"] = df["Product Name"].str.strip().str.title()

df["City"] = df["City"].str.strip().str.title()

df["Payment Mode"] = df["Payment Mode"].str.strip().str.title()

df["Sales Amount"] = pd.to_numeric(df["Sales Amount"], errors="coerce")
df["Sales Amount"] = df["Sales Amount"].fillna(df["Sales Amount"].median())

df["Payment Mode"] = df["Payment Mode"].fillna("Unknown")

# Check missing values again
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print(df.columns.tolist())

# Check duplicate records

print("\nDuplicate Records:")
print(df.duplicated().sum())

# Remove duplicate records

df = df.drop_duplicates()

print("\nDataset Shape After Removing Duplicates:")
print(df.shape)

print("\nDuplicate Records After Cleaning:")
print(df.duplicated().sum())

# Check data types

print("\nData Types:")
print(df.dtypes)

print("\nOriginal Order Date Samples:")
print(df["Order Date"].head(20).to_string())

print("\nUnique Order Date Formats:")
print(df["Order Date"].dropna().astype(str).unique()[:30])

# Convert Order Date correctly

order_date_text = df["Order Date"].astype(str).str.strip()

df["Order Date"] = pd.to_datetime(
    order_date_text,
    format="%d-%m-%Y",
    errors="coerce"
)

missing_dates = df["Order Date"].isna()

df.loc[missing_dates, "Order Date"] = pd.to_datetime(
    order_date_text.loc[missing_dates],
    format="%Y/%m/%d",
    errors="coerce"
)

# Convert Quantity
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")

df["Quantity"] = df["Quantity"].fillna(df["Quantity"].median())

print("\nUpdated Data Types:")
print(df.dtypes)

print("\nMissing Dates:")
print(df["Order Date"].isnull().sum())



df["Quantity"] = df["Quantity"].fillna(df["Quantity"].median())

# Check updated data types
print("\nUpdated Data Types:")
print(df.dtypes)

# Detect outliers using IQR method

Q1 = df["Sales Amount"].quantile(0.25)
Q3 = df["Sales Amount"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["Sales Amount"] < lower_limit) |
    (df["Sales Amount"] > upper_limit)
]

print("\nNumber of Outliers:", len(outliers))
print(outliers[["Sales Amount"]])

# Handle outliers using IQR method

df["Sales Amount"] = np.where(
    df["Sales Amount"] > upper_limit,
    upper_limit,
    df["Sales Amount"]
)

# Check outliers again

print("\nOutliers After Cleaning:")

print(
    ((df["Sales Amount"] < lower_limit) |
     (df["Sales Amount"] > upper_limit)).sum()
)

# Check categorical columns

print("\nCategorical Columns:")
print(df.select_dtypes(include="object").columns.tolist())

# Categorical Data Encoding

df = pd.get_dummies(
    df,
    columns=["Product Name", "City", "Payment Mode"],
    dtype=int
)

print("\nDataset After Encoding:")
print(df.head())

print("\nNew Dataset Shape:")
print(df.shape)

# Export cleaned dataset

df.to_csv("data/retail_sales_cleaned.csv", index=False)

print("\nCleaned Dataset Exported Successfully!")

print("\nFinal Dataset Verification:")

print("Missing Values:")
print(df.isnull().sum())

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nStatistical Analysis:")
print(df.describe())

print("\nColumn Information:")
print(df.info())

print("\nMissing Values Check:")
print(df.isnull().sum())

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("\nDataset Overview:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Sales Analysis by Product

product_sales = {
    'Headphones': (df['Product Name_Headphones'] * df['Sales Amount']).sum(),
    'Keyboard': (df['Product Name_Keyboard'] * df['Sales Amount']).sum(),
    'Laptop': (df['Product Name_Laptop'] * df['Sales Amount']).sum(),
    'Mouse': (df['Product Name_Mouse'] * df['Sales Amount']).sum(),
    'Phone': (df['Product Name_Phone'] * df['Sales Amount']).sum()
}

product_sales = pd.Series(product_sales)

print("\nSales by Product:")
print(product_sales)

product_sales.plot(kind='bar', figsize=(8, 5))

plt.title('Sales by Product')
plt.xlabel('Product Name')
plt.ylabel('Total Sales')

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('sales_by_product.png')
plt.show()

# Monthly Sales Analysis

df['Month'] = df['Order Date'].dt.month

monthly_sales = df.groupby('Month')['Sales Amount'].sum()

print("\nMonthly Sales:")
print(monthly_sales)

monthly_sales.plot(kind='line', marker='o', figsize=(10, 5))

plt.title('Monthly Sales Trend')
plt.xlabel('Month')
plt.ylabel('Total Sales')
plt.grid(True)

plt.tight_layout()
plt.savefig('monthly_sales_analysis.png')
plt.show()

# Sales Analysis by City

city_sales = {
    'Amravati': (df['City_Amravati'] * df['Sales Amount']).sum(),
    'Mumbai': (df['City_Mumbai'] * df['Sales Amount']).sum(),
    'Nagpur': (df['City_Nagpur'] * df['Sales Amount']).sum(),
    'Nashik': (df['City_Nashik'] * df['Sales Amount']).sum(),
    'Pune': (df['City_Pune'] * df['Sales Amount']).sum()
}

city_sales = pd.Series(city_sales)

print("\nSales by City:")
print(city_sales)

city_sales.plot(kind='bar', figsize=(8, 5))

plt.title('Sales by City')
plt.xlabel('City')
plt.ylabel('Total Sales')

plt.tight_layout()
plt.savefig('sales_by_city.png')
plt.show()

# Payment Mode Analysis

payment_sales = {
    'Card': df['Payment Mode_Card'].sum(),
    'Cash': df['Payment Mode_Cash'].sum(),
    'Net Banking': df['Payment Mode_Net Banking'].sum(),
    'UPI': df['Payment Mode_Upi'].sum()
}

payment_sales = pd.Series(payment_sales)

print("\nPayment Mode Analysis:")
print(payment_sales)

payment_sales.plot(kind='pie', autopct='%1.1f%%', figsize=(7, 7))

plt.title('Payment Mode Distribution')
plt.ylabel('')
plt.savefig('payment_mode_analysis.png')
plt.show()

# Correlation Heatmap

numeric_data = df.select_dtypes(include=['number'])

correlation = numeric_data.corr()

plt.figure(figsize=(12, 8))

sns.heatmap(correlation, annot=False, cmap='coolwarm')

plt.title('Correlation Heatmap')

plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.show()