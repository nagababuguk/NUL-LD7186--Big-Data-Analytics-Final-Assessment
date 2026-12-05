import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('FB_stock_history.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)
df['Daily_Return'] = df['Close'].pct_change()

# Save Figure 1 as PNG
desc = df[['Adj Close', 'Close', 'High', 'Low', 'Open', 'Volume', 'Daily_Return']].describe().round(4)
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.axis('off')
tbl = ax.table(cellText=desc.values, rowLabels=desc.index, colLabels=desc.columns, loc='center', cellLoc='right')
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.scale(1, 1.4)
plt.title('Figure 1: Descriptive Statistics', fontweight='bold', pad=10)
plt.savefig('Figure_1.png', dpi=300, bbox_inches='tight')
plt.close()

# Save Figure 2 as PNG
quality_text = (
    f"Missing Values per Column:\n{df.isnull().sum().to_string()}\n\n"
    f"Exact Duplicate Rows: {df.duplicated().sum()}\n"
    f"Duplicate Dates:      {df['Date'].duplicated().sum()}\n"
    f"Chronological Order:  {df['Date'].is_monotonic_increasing}\n"
    f"Date Range:           {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}"
)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.axis('off')
ax.text(0.05, 0.95, quality_text, transform=ax.transAxes, fontsize=10, verticalalignment='top', family='monospace')
plt.title('Figure 2: Data Quality Checks', fontweight='bold')
plt.savefig('Figure_2.png', dpi=300, bbox_inches='tight')
plt.close()

print("Done! Check your folder for Figure_1.png and Figure_2.png.")
