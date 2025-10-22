# PortfolioOptimization
# Portfolio Optimization Analysis Report
## S&P 500 Stock Selection and Performance Analysis (2022-2023)

**Date:** December 2024  
**Analysis Period:** 2022 (In-Sample) vs 2023 (Out-of-Sample)  
**Dataset:** 521 S&P 500 stocks with complete data  
**Methodology:** Modern Portfolio Theory with SLSQP Optimization  

---

## Executive Summary

This analysis implements three distinct portfolio optimization strategies across the S&P 500 universe, comparing in-sample (2022) performance against out-of-sample (2023) results. The study reveals significant performance degradation when optimized portfolios are applied to new market conditions, highlighting the critical importance of out-of-sample validation in portfolio management.

**Key Findings:**
- **In-Sample Performance (2022):** Max Return portfolio achieved 48.97% cumulative return
- **Out-of-Sample Performance (2023):** Same portfolio achieved only 1.41% cumulative return
- **Performance Degradation:** -47.56% difference between periods
- **Best Risk-Adjusted Performance:** Max Sharpe portfolio maintained more consistent performance across both periods

---

## Methodology and Setup

### Data Processing Pipeline

**Step 1: Data Loading and Preprocessing**
- Analyzed 534 individual S&P 500 tickers (excluding index funds)
- Successfully loaded 521 stocks with complete overlapping data
- Date range: 2022-01-03 to 2022-12-30 (251 trading days)
- Applied robust filtering to ensure 80%+ stock coverage per trading day
- Removed stocks with >20% missing data to maintain data quality

**Step 2: Price Normalization and Returns Calculation**
- Normalized all prices to start from 1.0: `normalized = prices / prices.iloc[0]`
- Computed daily returns using percentage change: `returns = prices.pct_change()`
- Annualized metrics using 252 trading days constant

**Step 3: Stock Metrics Computation**
For each stock, calculated three key metrics:
- **Total Return:** `(final_price - initial_price) / initial_price`
- **Volatility:** Standard deviation of daily returns
- **Sharpe Ratio:** `(mean_daily_return - risk_free_rate) / volatility * sqrt(252)`

**Step 4: Candidate Set Selection**
- **Set A (Top Returns):** 20 stocks with highest total returns using PriorityQueue
- **Set B (Low Volatility):** 20 stocks with lowest volatility using PriorityQueue
- Used efficient heap-based selection for O(n log k) complexity

### Optimization Framework

**Mathematical Formulation:**
```
Minimize: f(weights, prices)
Subject to: 
  - Σ w_i = 1 (weights sum to 100%)
  - 0 ≤ w_i ≤ 1 (no shorting, no leverage)
  - Initial guess: w_i = 1/n (equal weights)
```

**Optimization Method:** Sequential Least Squares Programming (SLSQP)
- **Bounds:** `[(0.0, 1.0)] * n` for each weight
- **Constraint:** `{'type': 'eq', 'fun': lambda w: float(np.sum(w)) - 1.0}`
- **Initial Guess:** Equal weights `np.ones(n) / n`

**Three Optimization Objectives:**

1. **Minimum Volatility Portfolio**
   - Objective: `minimize portfolio_volatility(weights, prices)`
   - Goal: Minimize portfolio risk (standard deviation of returns)

2. **Maximum Sharpe Ratio Portfolio**
   - Objective: `minimize -sharpe_ratio(weights, prices)`
   - Goal: Maximize risk-adjusted returns

3. **Maximum Return Portfolio**
   - Objective: `minimize -expected_return(weights, prices)`
   - Goal: Maximize absolute returns

---

## Results and Analysis

### In-Sample Performance (2022)

**Top Performing Stocks by Category:**
- **Best Sharpe Ratio:** MRK (2.11) - Merck & Co.
- **Best Total Return:** OXY (104.5%) - Occidental Petroleum
- **Lowest Volatility:** DJIA (0.92%) - Dow Jones Industrial Average

**Portfolio Optimization Results:**

| Portfolio Type | Cumulative Return | Volatility | Sharpe Ratio | Key Holdings |
|----------------|------------------|------------|--------------|--------------|
| **Min Volatility** | -1.57% | 0.65% | -0.10 | GLD (34.9%), JNJ (15.7%), TLT (15.1%) |
| **Max Sharpe** | 48.25% | 1.24% | 2.11 | MRK (97.3%), HSY (2.5%) |
| **Max Return** | 48.97% | 1.26% | 2.11 | MRK (93.1%), DJIA (6.9%) |

### Out-of-Sample Performance (2023)

**Performance Degradation Analysis:**

| Portfolio Type | 2022 Return | 2023 Return | Performance Change |
|----------------|-------------|-------------|-------------------|
| **Min Volatility** | -1.57% | +1.92% | +3.49% |
| **Max Sharpe** | 48.25% | 0.44% | -47.81% |
| **Max Return** | 48.97% | 1.41% | -47.56% |

### Key Insights

**1. Overfitting and Look-Ahead Bias**
The dramatic performance degradation (-47.56% for Max Return portfolio) demonstrates classic overfitting to historical data. The 2022 optimization was perfectly tuned to that year's unique market conditions, particularly the energy sector boom driven by geopolitical events.

**2. Concentration Risk**
The Max Return and Max Sharpe portfolios showed extreme concentration:
- **Max Sharpe:** 97.3% in MRK (Merck)
- **Max Return:** 93.1% in MRK, 6.9% in DJIA
- This concentration worked in 2022 but failed in 2023 due to single-stock risk

**3. Market Regime Change**
2022 was characterized by:
- Energy sector dominance (OXY: +104%, HES: +87%, MPC: +82%)
- Russia-Ukraine war driving commodity prices
- Supply chain disruptions

2023 showed:
- Energy sector normalization
- Different sector leadership
- Changed macroeconomic environment

**4. Risk-Adjusted Performance**
The Min Volatility portfolio showed the most consistent performance across both periods, with actual improvement in 2023 (+3.49% change), demonstrating the value of risk management.

---

## Conclusions and Recommendations

### Critical Findings

1. **Out-of-Sample Validation is Essential:** The 47.56% performance degradation highlights the importance of testing optimized portfolios on unseen data.

2. **Concentration Risk is Dangerous:** Single-stock concentrations of 90%+ create unacceptable risk, regardless of historical performance.

3. **Market Regime Changes Matter:** Optimized portfolios can fail dramatically when market conditions change.

4. **Risk Management Outperforms:** The Min Volatility portfolio showed the most consistent performance across both periods.

### Recommendations for Portfolio Management

1. **Regular Rebalancing:** Update portfolio weights quarterly or semi-annually
2. **Diversification Constraints:** Limit single-stock weights to <10%
3. **Risk-Adjusted Optimization:** Prioritize Sharpe ratio over raw returns
4. **Regime-Aware Models:** Incorporate market condition indicators
5. **Out-of-Sample Testing:** Always validate on unseen data before deployment

### Technical Improvements

1. **Transaction Cost Modeling:** Include realistic trading costs
2. **Liquidity Constraints:** Account for market impact of large positions
3. **Dynamic Optimization:** Update weights based on changing market conditions
4. **Robust Optimization:** Use techniques that are less sensitive to outliers

---

## Technical Implementation Details

**Software Stack:**
- Python 3.x with NumPy, Pandas, SciPy
- Optimization: scipy.optimize.minimize with SLSQP method
- Data Processing: 521 stocks × 251 trading days
- Visualization: Matplotlib for performance plots

**Computational Efficiency:**
- PriorityQueue-based stock selection: O(n log k)
- SLSQP optimization: O(n³) per iteration
- Total runtime: ~2-3 minutes for full analysis

**Data Quality:**
- 521 stocks with complete data coverage
- Robust filtering for missing data
- Date alignment across all securities
- Outlier detection and handling

---

*This analysis demonstrates both the power and limitations of quantitative portfolio optimization, emphasizing the critical importance of out-of-sample validation and risk management in real-world portfolio management.*