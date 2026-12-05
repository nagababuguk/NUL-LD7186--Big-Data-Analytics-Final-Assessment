# LD7186 – Big Data Analytics

## Project Overview

- University: Northumbria University London
- Module: LD7186 – Big Data Analytics
- Programming Language: Python
- Development Environment: Visual Studio Code
- Visualisation Platform: Tableau Public

## Dataset

The Python analysis uses historical Facebook (Meta) stock market data covering 18 May 2012 to 13 April 2026.

- Original dataset: 3,494 rows and 7 columns
- Processed dataset: 3,493 rows and 12 columns

## Project Files

| File | Description |
|---|---|
| FB_stock_history.csv | Original stock market dataset |
| FB_stock_processed.csv | Preprocessed dataset |
| image1.py | Exploratory data analysis |
| task3_preprocessing.py | Data cleaning and feature engineering |
| task3_statistical_analysis.py | Statistical testing and visualisation |
| requirements.txt | Python package dependencies |
| Figure_*.png | Generated analytical visualisations |

## Research Questions and Methods

| Research Question | Statistical Method |
|---|---|
| Normality of daily stock returns | Jarque–Bera and Shapiro–Wilk |
| Weekday return differences | Kruskal–Wallis |
| Volatility differences between periods | Median-centred Levene's test |
| Trading volume and absolute returns | Spearman's rank correlation |

Significance level: 0.05.

## Key Findings

- Daily stock returns exhibit non-normality and heavy tails.
- No statistically significant weekday return differences were identified.
- Return variance increased by approximately 57% from 2022 onwards compared with 2012–2021.
- Trading volume and absolute daily returns exhibit a moderate positive correlation (0.423870).
- Autocorrelation diagnostics indicate evidence consistent with volatility clustering.

Statistical results should be interpreted cautiously due to potential temporal dependence in financial data.

## Installation

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

## Execution

Run the following scripts from the project directory:

```bash
python image1.py
python task3_preprocessing.py
python task3_statistical_analysis.py
```

## Tableau Dashboard

The interactive Health and Lifestyle Analytics Dashboard includes:

- Abnormal blood pressure by occupation
- Maximum and minimum daily steps
- BMI, stress and blood pressure analysis
- Correlation analysis
- Physical activity and sleep duration
- Interactive occupational filtering

[View Tableau Public Dashboard](https://public.tableau.com/app/profile/naga.babu.goudaperu/viz/LD7186-HealthandLifestyleAnalytics/HealthandLifestyleAnalyticsDashboard)

## Project Purpose

This project was developed for academic purposes as part of the LD7186 Big Data Analytics module.
