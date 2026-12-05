import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

df = pd.read_csv('FB_stock_history.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)
df['Daily_Return'] = df['Close'].pct_change()
df['Weekday'] = df['Date'].dt.day_name()

print("=== FIGURE 1: DESCRIPTIVE STATISTICS ===")
print(df[['Adj Close', 'Close', 'High', 'Low', 'Open', 'Volume', 'Daily_Return']].describe())

print("\n=== FIGURE 2: DATA QUALITY CHECKS ===")
print("Missing values per column:\n", df.isnull().sum())
print("\nExact duplicate rows:", df.duplicated().sum())
print("Duplicate dates:", df['Date'].duplicated().sum())
print("Is Date strictly increasing:", df['Date'].is_monotonic_increasing)
print(f"Date range: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}")

# Figure 3: Closing price over time
plt.figure(figsize=(10, 5))
plt.plot(df['Date'], df['Close'], color='#1877F2', linewidth=1.2)
plt.title('Figure 3: Meta (FB) Closing Price, 2012–2026', fontsize=12, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Closing Price (USD)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('Figure_3.png', dpi=300, bbox_inches='tight')
plt.close()

# Figure 4: Trading volume over time
plt.figure(figsize=(10, 5))
plt.bar(df['Date'], df['Volume'] / 1e6, color='#4267B2', width=2.5, alpha=0.8)
plt.title('Figure 4: Daily Trading Volume (Millions), 2012–2026', fontsize=12, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Volume (Millions of Shares)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('Figure_4.png', dpi=300, bbox_inches='tight')
plt.close()

# Figure 5: Histogram of daily returns with normal curve
returns = df['Daily_Return'].dropna()
plt.figure(figsize=(10, 5))
sns.histplot(returns, bins=80, stat='density', color='#1877F2', alpha=0.6, label='Empirical Returns')
mu, std = norm.fit(returns)
x = np.linspace(returns.min(), returns.max(), 200)
plt.plot(x, norm.pdf(x, mu, std), 'r-', linewidth=2, label=f'Normal Curve (μ={mu:.4f}, σ={std:.4f})')
plt.title('Figure 5: Distribution of Daily Returns vs. Normal Distribution', fontsize=12, fontweight='bold')
plt.xlabel('Daily Return')
plt.ylabel('Density')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('Figure_5.png', dpi=300, bbox_inches='tight')
plt.close()

# Figure 6: Boxplot of returns by weekday
weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
plt.figure(figsize=(10, 5))
sns.boxplot(data=df.dropna(subset=['Daily_Return']), x='Weekday', y='Daily_Return', order=weekday_order, palette='Blues')
plt.axhline(0, color='red', linestyle='--', linewidth=1)
plt.title('Figure 6: Distribution of Daily Returns by Weekday', fontsize=12, fontweight='bold')
plt.xlabel('Weekday')
plt.ylabel('Daily Return')
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('Figure_6.png', dpi=300, bbox_inches='tight')
plt.close()


# Figure 7: Correlation heatmap (price level, volume, returns)
df['Abs_Return'] = df['Daily_Return'].abs()

corr_cols = ['Close', 'Volume', 'Daily_Return', 'Abs_Return']
corr = df[corr_cols].corr(method='spearman')

plt.figure(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            vmin=-1, vmax=1, linewidths=0.5)
plt.title('Figure 7: Spearman Correlation of Price, Volume and Returns',
          fontsize=12, fontweight='bold')
plt.savefig('Figure_7.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nAll charts (Figure_3.png to Figure_7.png) saved successfully!")

print("Skewness:", df["Daily_Return"].skew())
print("Excess Kurtosis:", df["Daily_Return"].kurt())
