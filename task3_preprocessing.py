import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("FB_stock_history.csv")

# Original dataset dimensions
print("Original dataset shape:", df.shape)

# Check missing values
print("\nOriginal missing values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate rows:", df.duplicated().sum())

# Check data types
print("\nOriginal data types:")
print(df.dtypes)

# Convert Date to datetime
df["Date"] = pd.to_datetime(df["Date"])

# Sort data chronologically
df = df.sort_values("Date").reset_index(drop=True)

# Remove duplicates if present
df = df.drop_duplicates()

# Calculate daily returns
df["Daily_Return"] = df["Close"].pct_change(fill_method=None)

# Calculate absolute daily returns
df["Abs_Return"] = df["Daily_Return"].abs()

# Extract weekday and year
df["Weekday"] = df["Date"].dt.day_name()
df["Year"] = df["Date"].dt.year

# Create periods for volatility analysis
df["Period"] = np.where(
    df["Year"] < 2022,
    "2012-2021",
    "2022-2026"
)

# Remove undefined first daily return
df = df.dropna(subset=["Daily_Return"])
df = df.reset_index(drop=True)

# Display processed dataset dimensions
print("\nProcessed dataset shape:", df.shape)

# Check missing values after preprocessing
print("\nMissing values after preprocessing:")
print(df.isnull().sum())

# Check remaining duplicate records
print("\nDuplicates after preprocessing:",
      df.duplicated().sum())

# Display derived analytical features
print("\nFirst five rows of derived features:")
print(df[["Date", "Daily_Return", "Abs_Return",
          "Weekday", "Year", "Period"]]
      .head().to_string(index=False))

# Display observations by period
print("\nObservations by period:")
print(df["Period"].value_counts())

# Save processed dataset
df.to_csv("FB_stock_processed.csv", index=False)
