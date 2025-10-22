"""
optimization_analysis.py — Starter skeleton (NO solutions).

Submission directory (zip the folder):
Wk06f-optimization_analysis/
    optimization_analysis.py
    data/           # CSVs (Date, Adj Close)
    tests/          # your tests

Rules:
- Use only CSVs in data/ (columns: Date, Adj Close). No web I/O.
- Keep function names and signatures unchanged.
- Annualization constant TRADING_DAYS = 252
RISK_FREE_DAILY = 0.0  # starter default; autograder assumes 0.0 unless overridden.
- Weights: 0 <= w_i <= 1 and sum(weights) == 1.
"""

from pathlib import Path
from typing import List, Tuple, Dict, Callable
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import heapq
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

TRADING_DAYS = 252
RISK_FREE_DAILY = 0.0  # starter default; autograder assumes 0.0 unless overridden

# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------

def load_data(symbols: List[str], start_date: str, end_date: str, data_dir: str = "data", 
              show_progress: bool = True) -> pd.DataFrame:
    """
    Load adjusted close prices for symbols from CSVs in data_dir.
    CSV must have columns: 'Date', 'Adj Close'.
    Returns DataFrame indexed by Date with one column per symbol.
    Date filter: inclusive range [start_date, end_date].
    """
    frames = []
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    failed_symbols = []
    
    if show_progress:
        print(f"Loading data for {len(symbols)} symbols...")
    
    for i, s in enumerate(symbols):
        if show_progress and (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(symbols)} symbols...")
            
        csv_path = Path(data_dir) / f"{s}.csv"
        if not csv_path.exists():
            failed_symbols.append(s)
            continue
            
        try:
            df = pd.read_csv(csv_path, parse_dates=["Date"], usecols=["Date", "Adj Close"])
            df = df.rename(columns={"Adj Close": s}).set_index("Date").sort_index()
            # inclusive date filter
            df = df.loc[(df.index >= start_date) & (df.index <= end_date), [s]]
            if not df.empty:
                frames.append(df)
        except Exception as e:
            failed_symbols.append(f"{s} (error: {str(e)[:50]})")
            continue
    
    if failed_symbols:
        print(f"Warning: Failed to load {len(failed_symbols)} symbols: {failed_symbols[:10]}{'...' if len(failed_symbols) > 10 else ''}")
    
    if not frames:
        raise ValueError("No data loaded. Check symbols or data_dir.")
    
    if show_progress:
        print(f"Successfully loaded {len(frames)} symbols, concatenating data...")
    
    # Concatenate all data first
    prices = pd.concat(frames, axis=1)
    
    if prices.empty:
        raise ValueError("No data loaded. Check symbols or data_dir.")
    
    # Find the common date range where most stocks have data
    # Count non-null values per date
    non_null_counts = prices.count(axis=1)
    
    # Find dates where at least 80% of stocks have data
    min_stocks_threshold = max(1, int(len(frames) * 0.8))
    valid_dates = non_null_counts >= min_stocks_threshold
    
    if valid_dates.sum() == 0:
        # If no date has 80% coverage, use 50%
        min_stocks_threshold = max(1, int(len(frames) * 0.5))
        valid_dates = non_null_counts >= min_stocks_threshold
    
    if valid_dates.sum() == 0:
        # If still no dates, use any date with at least 1 stock
        min_stocks_threshold = 1
        valid_dates = non_null_counts >= min_stocks_threshold
    
    if valid_dates.sum() == 0:
        raise ValueError("No overlapping dates across symbols in the given range.")
    
    # Filter to valid dates and drop columns with too many missing values
    prices_filtered = prices[valid_dates]
    
    # Drop stocks that have more than 20% missing values in the filtered period
    missing_threshold = 0.2
    stocks_to_keep = (prices_filtered.isnull().sum() / len(prices_filtered)) <= missing_threshold
    prices_final = prices_filtered.loc[:, stocks_to_keep]
    
    if show_progress:
        print(f"Filtered to {len(prices_final)} dates with {prices_final.shape[1]} stocks")
        print(f"Date range: {prices_final.index[0].strftime('%Y-%m-%d')} to {prices_final.index[-1].strftime('%Y-%m-%d')}")
    
    return prices_final

# ---------------------------------------------------------------------------
# Step 2: Normalize & daily returns
# ---------------------------------------------------------------------------

def normalize_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Return prices normalized column-wise by the first row.
    """
    # Normalize each column by dividing by its first value
    # This creates a relative performance index starting from 1.0
    normalized = prices / prices.iloc[0]
    return normalized

def daily_returns(series_or_df: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """
    Compute daily returns using previous row values.
    Return same type as input.
    """
    # TODO: implement

    daily_return = series_or_df.pct_change()

    return daily_return

# ---------------------------------------------------------------------------
# Step 3: Per-stock metrics
# ---------------------------------------------------------------------------

def compute_stock_metrics(prices: pd.DataFrame, rf: float = 0.0, show_progress: bool = True) -> pd.DataFrame:
    """
    For each stock column in prices, compute:
      total_return, volatility (std of daily returns), sharpe (annualized).
    Return a DataFrame with index = symbols and columns:
      ['total_return', 'volatility', 'sharpe']
    """    
    symbols = prices.columns.tolist()
    n_stocks = len(symbols)

    if show_progress:
        print(f"Computing metrics for {n_stocks} stocks...")

    total_returns = []
    volatilities = []
    sharpes = []

    for i, stock in enumerate(symbols):
        if show_progress and (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{n_stocks} stocks...")

        # calculate total return
        initial_price = prices[stock].iloc[0]
        final_price = prices[stock].iloc[-1]
        total_return = (final_price - initial_price) / initial_price
        total_returns.append(total_return)

        # compute  returns
        returns = daily_returns(prices[stock])

        daily_volatility = returns.std()
        volatilities.append(daily_volatility)

        # Sharpe ratio
        # annualized_excess_return / annualized_volatility
        daily_excess_return = returns.mean() - RISK_FREE_DAILY
        annualized_excess_return = daily_excess_return * TRADING_DAYS
        annualized_volatility = daily_volatility * np.sqrt(TRADING_DAYS)

        sharpe = annualized_excess_return / annualized_volatility if annualized_volatility > 0 else 0.0
        sharpes.append(sharpe)

    if show_progress:
        print(f"Completed computing metrics for all {n_stocks} stocks")

    df = pd.DataFrame({
        'total_return': total_returns, 
        'volatility': volatilities,
        'sharpe': sharpes
    }, index = symbols)

    return df

# ---------------------------------------------------------------------------
# Step 4: Candidate sets
# ---------------------------------------------------------------------------

def select_sets(metrics: pd.DataFrame, k: int = 10) -> Tuple[List[str], List[str]]:
    """
    Input metrics from compute_stock_metrics().
    Return two lists of symbols:
      set_a: top-k by total_return
      set_b: bottom-k by volatility
    """
    # Using pq to efficiently get top-k stocks by total_return
    # For set_a: top-k by total_return 
    total_return_heap = []
    for symbol, row in metrics.iterrows():
        total_return = row['total_return']
        # Use negative value for max-heap behavior
        heapq.heappush(total_return_heap, (-total_return, symbol))
    
    # Extract top-k by total_return
    set_a = []
    for _ in range(min(k, len(total_return_heap))):
        neg_return, symbol = heapq.heappop(total_return_heap)
        set_a.append(symbol)
    
    # For set_b: bottom-k by volatility 
    # Use pq to get lowest volatility stocks
    volatility_heap = []
    for symbol, row in metrics.iterrows():
        volatility = row['volatility']
        # Use positive value for min-heap behav
        heapq.heappush(volatility_heap, (volatility, symbol))
    
    # Extract bottom-k by volatility
    set_b = []
    for _ in range(min(k, len(volatility_heap))):
        vol, symbol = heapq.heappop(volatility_heap)
        set_b.append(symbol)
    
    return set_a, set_b

def subset_prices(prices: pd.DataFrame, symbols: List[str]) -> pd.DataFrame:
    """
    Return a prices DataFrame containing only the given symbols.
    """
    return prices[symbols].copy()

# ---------------------------------------------------------------------------
# Step 5: Objectives
# ---------------------------------------------------------------------------

def get_portfolio_value(prices: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """
    Normalize prices, apply weights, and return portfolio daily value as Series.
    """
    # Normalize prices to start from 1.0
    normalized_prices = normalize_prices(prices)
    
    # Apply weights to get portfolio value
    portfolio_value = (normalized_prices * weights).sum(axis=1)
    
    return portfolio_value

def get_portfolio_stats(port_val: pd.Series, rf: float = RISK_FREE_DAILY) -> Tuple[float, float, float]:
    """
    Compute (avg_daily_ret, volatility, sharpe_annualized) for a portfolio value Series.
    Sharpe annualization uses sqrt(TRADING_DAYS). rf is daily risk-free rate.
    """
    # Calculate daily returns
    daily_ret = daily_returns(port_val)
    
    # Average daily return
    avg_daily_ret = daily_ret.mean()
    
    # Volatility (standard deviation of daily returns)
    volatility = daily_ret.std()
    
    # Sharpe ratio (annualized)
    daily_excess_return = avg_daily_ret - rf
    annualized_excess_return = daily_excess_return * TRADING_DAYS
    annualized_volatility = volatility * np.sqrt(TRADING_DAYS)
    
    sharpe_annualized = annualized_excess_return / annualized_volatility if annualized_volatility > 0 else 0.0
    
    return avg_daily_ret, volatility, sharpe_annualized

def portfolio_volatility(weights: np.ndarray, prices: pd.DataFrame) -> float:
    """
    Objective to MINIMIZE: standard deviation of portfolio daily returns.
    """
    # Get portfolio value
    port_val = get_portfolio_value(prices, weights)
    
    # Calculate daily returns
    daily_ret = daily_returns(port_val)
    
    # Return volatility (standard deviation)
    return float(daily_ret.std())

def portfolio_neg_sharpe(weights: np.ndarray, prices: pd.DataFrame, rf: float = 0.0) -> float:
    """
    Objective to MINIMIZE: negative of Sharpe ratio (annualized).
    """
    # Get portfolio value
    port_val = get_portfolio_value(prices, weights)
    
    # Get portfolio stats
    avg_daily_ret, volatility, sharpe_annualized = get_portfolio_stats(port_val, rf)
    
    # Return negative Sharpe ratio (to minimize)
    return float(-sharpe_annualized)

def portfolio_neg_return(weights: np.ndarray, prices: pd.DataFrame) -> float:
    """
    Objective to MINIMIZE: negative of expected daily portfolio return.
    """
    # Get portfolio value
    port_val = get_portfolio_value(prices, weights)
    
    # Calculate daily returns
    daily_ret = daily_returns(port_val)
    
    # Return negative of average daily return (to minimize)
    return float(-daily_ret.mean())

# ---------------------------------------------------------------------------
# Step 6: Optimizer
# ---------------------------------------------------------------------------

def optimize_portfolio(prices: pd.DataFrame, objective_fn: Callable, **obj_kwargs) -> Tuple[np.ndarray, float]:
    """
    Minimize objective_fn(weights, prices, **obj_kwargs) using SLSQP with:
      - bounds: 0 <= w_i <= 1
      - equality constraint: sum(weights) == 1
      - initial guess: equal weights
    Returns (weights, objective_value).
    """
    n = len(prices.columns)
    
    # Initial guess: equal weights
    x0 = np.ones(n) / n
    
    # Bounds: each weight between 0 and 1
    bounds = [(0.0, 1.0)] * n
    
    # Constraint: weights must sum to 1
    constraints = {
        'type': 'eq',
        'fun': lambda w: float(np.sum(w)) - 1.0
    }
    
    # Optimize using SLSQP
    result = minimize(
        fun=objective_fn,
        x0=x0,
        args=(prices,),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        **obj_kwargs
    )
    
    if not result.success:
        print(f"Optimization failed: {result.message}")
    
    return result.x, result.fun

# ---------------------------------------------------------------------------
# Step 7: Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_portfolio(prices: pd.DataFrame, weights: np.ndarray, rf: float = 0.0) -> Dict[str, float]:
    """
    Compute summary stats for a portfolio on given prices:
      {'cum_return', 'avg_daily_ret', 'volatility', 'sharpe'}
    """
    # Get portfolio value
    port_val = get_portfolio_value(prices, weights)
    
    # Calculate cumulative return
    cum_return = (port_val.iloc[-1] - port_val.iloc[0]) / port_val.iloc[0]
    
    # Get portfolio stats
    avg_daily_ret, volatility, sharpe_annualized = get_portfolio_stats(port_val, rf)
    
    return {
        'cum_return': float(cum_return),
        'avg_daily_ret': float(avg_daily_ret),
        'volatility': float(volatility),
        'sharpe': float(sharpe_annualized)
    }

def compare_with_benchmark(port_val: pd.Series, spy_series: pd.Series) -> Dict[str, float]:
    """
    Compare normalized portfolio values vs SPY series.
    Return dict with at least {'correlation'}.
    """
    # Normalize both series to start from 1.0
    port_normalized = port_val / port_val.iloc[0]
    spy_normalized = spy_series / spy_series.iloc[0]
    
    # Calculate correlation
    correlation = port_normalized.corr(spy_normalized)
    
    # Calculate additional metrics
    port_ret = daily_returns(port_normalized)
    spy_ret = daily_returns(spy_normalized)
    
    # Calculate tracking error (volatility of difference in returns)
    diff_returns = port_ret - spy_ret
    tracking_error = diff_returns.std() * np.sqrt(TRADING_DAYS)  # Annualized
    
    # Calculate information ratio (excess return / tracking error)
    excess_return = (port_ret.mean() - spy_ret.mean()) * TRADING_DAYS  # Annualized
    information_ratio = excess_return / tracking_error if tracking_error > 0 else 0.0
    
    return {
        'correlation': float(correlation),
        'tracking_error': float(tracking_error),
        'information_ratio': float(information_ratio)
    }


# ---------------------------------------------------------------------------
# Toy scalar and 2D examples for lecture/demo
# ---------------------------------------------------------------------------

def quad_func(x: float) -> float:
    """
    Simple convex scalar objective: f(x) = (x - 1.5)^2 + 0.5
    Global minimum at x=1.5.
    """
    return float((x - 1.5) ** 2 + 0.5)


def demo_minimize_scalar(x0: float = 3.0) -> tuple[float, float]:
    """
    Minimize quad_func starting from an initial guess x0.
    Returns (x_opt, f_opt). Prints a short summary.
    """
    res = minimize(lambda z: quad_func(z[0]), x0=[x0], method="BFGS")
    x_opt = float(res.x[0])
    f_opt = float(res.fun)
    print("Scalar demo: x0=", x0, "-> x*=", x_opt, " f*=", f_opt)
    return x_opt, f_opt


def bowl_func(w: np.ndarray) -> float:
    """
    2D convex bowl: f([x1,x2]) = x1^2 + x2^2
    Global minimum at (0,0).
    """
    w = np.asarray(w, dtype=float).ravel()
    return float(np.dot(w, w))


def demo_minimize_bowl(x0: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """
    Minimize bowl_func in R^2 from initial guess x0 (default [1,1]).
    Returns (w_opt, f_opt). Prints a short summary.
    """
    if x0 is None:
        x0 = np.array([1.0, 1.0], dtype=float)
    res = minimize(lambda v: bowl_func(v), x0=x0, method="BFGS")
    w_opt = res.x
    f_opt = float(res.fun)
    print("Bowl demo: x0=", x0, "-> w*=", w_opt, " f*=", f_opt)
    return w_opt, f_opt

# ---------------------------------------------------------------------------
# Toy objective: minimize squared error to a target weight vector
# ---------------------------------------------------------------------------

def toy_error(weights: np.ndarray, target: np.ndarray) -> float:
    """
    Sum of squared errors between weights and a target vector.
    Used only for demonstrating SLSQP with bounds + equality constraint.
    """
    diff = weights - target
    return float(np.dot(diff, diff))


def demo_minimize_toy(n: int = 4) -> tuple[np.ndarray, float]:
    """
    Minimize toy_error(weights, target) s.t. weights in [0,1], sum(weights)=1.
    Returns (weights, objective_value). Prints results for quick sanity-check.
    """
    target = np.array([0.5, 0.25, 0.15, 0.10], dtype=float)[:n]
    target = target / target.sum()  # ensure it sums to 1 even if n!=4

    x0 = np.ones(n, dtype=float) / n
    bounds = [(0.0, 1.0)] * n
    cons = {"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0}

    res = minimize(lambda w: toy_error(w, target),
                   x0=x0, method="SLSQP", bounds=bounds, constraints=cons)
    w = res.x
    val = res.fun
    print("Toy target:", target)
    print("Toy solution:", w)
    print("Sum(weights):", w.sum(), " obj:", val)
    return w, val


# ---------------------------------------------------------------------------
# Extra toy demos
# ---------------------------------------------------------------------------

def demo_quadratic():
    """
    Minimize f(x) = (x - 1.5)^2 + 0.5 with an initial guess of 3.0.
    Prints the result. Students can edit this to experiment.
    """
    f = lambda x: (x[0] - 1.5)**2 + 0.5
    res = minimize(f, x0=[3.0], method="SLSQP")
    print("Quadratic demo result:", res.x, " f(x)=", res.fun)
    return res.x, res.fun


def demo_paraboloid():
    """
    Minimize f(x1,x2) = x1^2 + x2^2 with initial guess [1,1].
    Prints the result. Students can edit this to experiment.
    """
    f = lambda v: v[0]**2 + v[1]**2
    res = minimize(f, x0=[1.0, 1.0], method="SLSQP")
    print("Paraboloid demo result:", res.x, " f(x)=", res.fun)
    return res.x, res.fun


# ---------------------------------------------------------------------------
# Additional toy examples + optional plotting
# ---------------------------------------------------------------------------

def toy_quad_1d(x: float) -> float:
    """f(x) = (x - 1.5)**2 + 0.5; convex, unique minimum at x=1.5."""
    return float((x - 1.5) ** 2 + 0.5)


def demo_minimize_toy_1d(x0: float = 3.0) -> tuple[float, float]:
    """
    Minimize the 1D toy quadratic using SLSQP.
    x0 = initial guess for x.
    Returns (x_star, f(x_star)).
    """
    # Wrap scalar into vector because minimize works with arrays
    x0_vec = np.array([x0], dtype=float)
    res = minimize(lambda v: toy_quad_1d(v[0]), x0_vec, method="SLSQP")
    x_star = float(res.x[0])
    f_star = toy_quad_1d(x_star)
    print("1D toy:", {"x0": x0, "x*": x_star, "f*": f_star})
    return x_star, f_star


def toy_paraboloid_2d(xy: np.ndarray) -> float:
    """f(x,y) = x**2 + y**2; convex, minimum at (0,0)."""
    x, y = float(xy[0]), float(xy[1])
    return x*x + y*y


def demo_minimize_toy_2d(x0: tuple[float, float] = (1.0, 1.0)) -> tuple[np.ndarray, float]:
    """
    Minimize the 2D paraboloid with SLSQP.
    Returns (xy_star, f(xy_star)).
    """
    x0_vec = np.array(x0, dtype=float)
    res = minimize(lambda v: toy_paraboloid_2d(v), x0_vec, method="SLSQP")
    xy_star = res.x
    f_star = toy_paraboloid_2d(xy_star)
    print("2D toy:", {"x0": x0, "x*": xy_star.tolist(), "f*": f_star})
    return xy_star, f_star


def plot_portfolio_performance(port_val_2022: pd.Series, port_val_2023: pd.Series, 
                              spy_2022: pd.Series, spy_2023: pd.Series,
                              portfolio_name: str = "Portfolio", 
                              save_path: str | None = None, show: bool = True):
    """
    Plot portfolio performance vs SPY for 2022 and 2023 periods.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Normalize all series to start from 1.0
    port_2022_norm = port_val_2022 / port_val_2022.iloc[0]
    port_2023_norm = port_val_2023 / port_val_2023.iloc[0]
    spy_2022_norm = spy_2022 / spy_2022.iloc[0]
    spy_2023_norm = spy_2023 / spy_2023.iloc[0]
    
    # Plot 2022 performance
    ax1.plot(port_2022_norm.index, port_2022_norm.values, 'b-', linewidth=2, label=f'{portfolio_name} 2022')
    ax1.plot(spy_2022_norm.index, spy_2022_norm.values, 'r--', linewidth=2, label='SPY 2022')
    ax1.set_title(f'{portfolio_name} vs SPY - 2022 (In-Sample)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Normalized Value', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    # Plot 2023 performance
    ax2.plot(port_2023_norm.index, port_2023_norm.values, 'b-', linewidth=2, label=f'{portfolio_name} 2023')
    ax2.plot(spy_2023_norm.index, spy_2023_norm.values, 'r--', linewidth=2, label='SPY 2023')
    ax2.set_title(f'{portfolio_name} vs SPY - 2023 (Out-of-Sample)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('Normalized Value', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()

def plot_all_portfolios_comparison(portfolios_2022: Dict[str, pd.Series], 
                                 portfolios_2023: Dict[str, pd.Series],
                                 spy_2022: pd.Series, spy_2023: pd.Series,
                                 save_path: str | None = None, show: bool = True):
    """
    Plot all three portfolio strategies vs SPY for both years.
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Normalize SPY
    spy_2022_norm = spy_2022 / spy_2022.iloc[0]
    spy_2023_norm = spy_2023 / spy_2023.iloc[0]
    
    # Colors for different portfolios
    colors = {'Min Vol': 'blue', 'Max Sharpe': 'green', 'Max Return': 'orange'}
    
    # Plot 2022 - All portfolios
    for name, port_val in portfolios_2022.items():
        port_norm = port_val / port_val.iloc[0]
        ax1.plot(port_norm.index, port_norm.values, 
                color=colors[name], linewidth=2, label=f'{name} 2022')
    
    ax1.plot(spy_2022_norm.index, spy_2022_norm.values, 'r--', linewidth=2, label='SPY 2022')
    ax1.set_title('All Portfolios vs SPY - 2022 (In-Sample)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Normalized Value', fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    # Plot 2023 - All portfolios
    for name, port_val in portfolios_2023.items():
        port_norm = port_val / port_val.iloc[0]
        ax2.plot(port_norm.index, port_norm.values, 
                color=colors[name], linewidth=2, label=f'{name} 2023')
    
    ax2.plot(spy_2023_norm.index, spy_2023_norm.values, 'r--', linewidth=2, label='SPY 2023')
    ax2.set_title('All Portfolios vs SPY - 2023 (Out-of-Sample)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Normalized Value', fontsize=10)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    
    # Plot 2022 vs 2023 comparison for each portfolio
    for i, (name, port_val_2022) in enumerate(portfolios_2022.items()):
        ax = ax3 if i == 0 else ax4
        port_2022_norm = port_val_2022 / port_val_2022.iloc[0]
        port_2023_norm = portfolios_2023[name] / portfolios_2023[name].iloc[0]
        
        ax.plot(port_2022_norm.index, port_2022_norm.values, 
               color=colors[name], linewidth=2, label=f'{name} 2022')
        ax.plot(port_2023_norm.index, port_2023_norm.values, 
               color=colors[name], linewidth=2, linestyle='--', label=f'{name} 2023')
        ax.plot(spy_2022_norm.index, spy_2022_norm.values, 'r-', linewidth=1, alpha=0.7, label='SPY 2022')
        ax.plot(spy_2023_norm.index, spy_2023_norm.values, 'r--', linewidth=1, alpha=0.7, label='SPY 2023')
        
        ax.set_title(f'{name} - 2022 vs 2023', fontsize=12, fontweight='bold')
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel('Normalized Value', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Combined plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()

# Optional plotting helpers (matplotlib; single-plot figures; no specific colors)
def plot_toy_1d(xmin=-1.0, xmax=4.0, n=200, show=True, save_path: str | None = None):
    import matplotlib.pyplot as plt
    xs = np.linspace(xmin, xmax, n)
    ys = [(xi - 1.5)**2 + 0.5 for xi in xs]
    plt.figure()
    plt.plot(xs, ys)
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("Toy 1D: (x - 1.5)^2 + 0.5")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_toy_2d_contour(xmin=-2.0, xmax=2.0, ymin=-2.0, ymax=2.0, n=200, show=True, save_path: str | None = None):
    import matplotlib.pyplot as plt
    xs = np.linspace(xmin, xmax, n)
    ys = np.linspace(ymin, ymax, n)
    XX, YY = np.meshgrid(xs, ys)
    ZZ = XX**2 + YY**2
    plt.figure()
    cs = plt.contour(XX, YY, ZZ, levels=12)
    plt.clabel(cs, inline=True, fontsize=8)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Toy 2D: x^2 + y^2")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

# ---------------------------------------------------------------------------
# Driver (optional)
# ---------------------------------------------------------------------------

def main():
    """
    Demo runner:
      - "--demo toy1d" to run 1D toy
      - "--demo toy2d" to run 2D toy
      - default: scans data/ for CSVs and prints head()
      - "--plot" adds a plot for the selected toy
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", choices=["toy1d", "toy2d"], default=None)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--savefig", type=str, default=None, help="Optional path to save plot")
    args = parser.parse_args()

    if args.demo == "toy1d":
        demo_minimize_toy_1d()
        if args.plot:
            plot_toy_1d(show=(args.savefig is None), save_path=args.savefig)
        return
    if args.demo == "toy2d":
        demo_minimize_toy_2d()
        if args.plot:
            plot_toy_2d_contour(show=(args.savefig is None), save_path=args.savefig)
        return

    # Default: load data, compute metrics, and rank stocks
    data_dir = Path("data")
    if not data_dir.exists():
        print("No data/ directory found.")
        return
    csvs = sorted([f for f in data_dir.glob("*.csv")])
    if not csvs:
        print("No CSV files in data/.")
        return
    
    # Load all available tickers (filter out index tickers that start with ^)
    symbols = [f.stem for f in csvs if not f.stem.startswith('^')]
    print(f"Found {len(symbols)} individual stock tickers out of {len(csvs)} total CSV files")
    print(f"Loading data for all {len(symbols)} stocks...")
    try:
        # Try 2022 first, if that fails, try a broader range
        try:
            df = load_data(symbols, "2022-01-01", "2022-12-31", data_dir=str(data_dir))
            print(f"Successfully loaded 2022 data: {df.shape[1]} symbols with {df.shape[0]} trading days")
        except ValueError as e:
            print(f"2022 data failed: {e}")
            print("Trying broader date range (2021-2023)...")
            df = load_data(symbols, "2021-01-01", "2023-12-31", data_dir=str(data_dir))
            print(f"Successfully loaded broader range data: {df.shape[1]} symbols with {df.shape[0]} trading days")
        
        print(f"Date range: {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}")
        print("\nFirst few rows of data:")
        print(df.head())
        
        # Compute stock metrics
        print("\nComputing stock metrics...")
        metrics = compute_stock_metrics(df)
        print(f"\nComputed metrics for {len(metrics)} stocks")
        print("\nTop 10 stocks by Sharpe ratio:")
        top_sharpe_stocks = metrics.nlargest(10, 'sharpe')
        print(top_sharpe_stocks)
        
        # Use select_sets to get top stocks by different metrics using PriorityQueue
        print("\n" + "="*60)
        print("STOCK RANKINGS")
        print("="*60)
        
        # Get top stocks by total return and lowest volatility using select_sets
        set_a, set_b = select_sets(metrics, k=10)
        
        print("\nTop 10 stocks by Total Return (set_a):")
        for i, symbol in enumerate(set_a, 1):
            total_ret = metrics.loc[symbol, 'total_return']
            print(f"{i:2d}. {symbol:10s} - Total Return: {total_ret:.4f}")
        
        print("\nTop 10 stocks by Low Volatility (set_b):")
        for i, symbol in enumerate(set_b, 1):
            vol = metrics.loc[symbol, 'volatility']
            print(f"{i:2d}. {symbol:10s} - Volatility: {vol:.4f}")
        
        # Additional ranking by Sharpe ratio for completeness
        print("\nTop 10 stocks by Sharpe Ratio:")
        sharpe_sorted = metrics.sort_values('sharpe', ascending=False)
        for i, (symbol, row) in enumerate(sharpe_sorted.head(10).iterrows(), 1):
            sharpe = row['sharpe']
            print(f"{i:2d}. {symbol:10s} - Sharpe: {sharpe:.4f}")
        
        # Summary statistics
        print("\n" + "="*60)
        print("SUMMARY STATISTICS")
        print("="*60)
        print(f"Total stocks analyzed: {len(metrics)}")
        print(f"Average Sharpe Ratio: {metrics['sharpe'].mean():.4f}")
        print(f"Average Total Return: {metrics['total_return'].mean():.4f}")
        print(f"Average Volatility: {metrics['volatility'].mean():.4f}")
        print(f"Best Sharpe Ratio: {metrics['sharpe'].max():.4f} ({metrics['sharpe'].idxmax()})")
        print(f"Best Total Return: {metrics['total_return'].max():.4f} ({metrics['total_return'].idxmax()})")
        print(f"Lowest Volatility: {metrics['volatility'].min():.4f} ({metrics['volatility'].idxmin()})")
        
        # Show top performers in each category
        print("\nTop 5 performers in each category:")
        print("\nTop 5 by Sharpe Ratio:")
        print(metrics.nlargest(5, 'sharpe')[['sharpe', 'total_return', 'volatility']])
        print("\nTop 5 by Total Return:")
        print(metrics.nlargest(5, 'total_return')[['total_return', 'sharpe', 'volatility']])
        print("\nTop 5 by Low Volatility:")
        print(metrics.nsmallest(5, 'volatility')[['volatility', 'sharpe', 'total_return']])
        
        # Step 5: Example Optimization - Min Volatility
        print("\n" + "="*60)
        print("PORTFOLIO OPTIMIZATION EXAMPLES")
        print("="*60)
        
        # Select a subset of stocks for optimization (use more stocks for better diversification)
        set_a, set_b = select_sets(metrics, k=20)  # Use larger subset for better diversification
        print(f"\nUsing subset A (top returns): {set_a[:10]}... (showing first 10)")
        print(f"Using subset B (low volatility): {set_b[:10]}... (showing first 10)")
        
        # Optimize minimum volatility portfolio
        print("\n1. MINIMUM VOLATILITY PORTFOLIO")
        print("-" * 40)
        prices_subset = subset_prices(df, set_b)  # Use low volatility stocks
        print(f"Optimizing with {len(prices_subset.columns)} stocks")
        print(f"Stocks: {list(prices_subset.columns)[:10]}{'...' if len(prices_subset.columns) > 10 else ''}")
        
        weights_min_vol, obj_val_min_vol = optimize_portfolio(
            prices_subset, 
            portfolio_volatility
        )
        
        # Format weights for clean display (only show weights > 1%)
        weights_dict_min_vol = {symbol: float(weight) for symbol, weight in zip(prices_subset.columns, weights_min_vol)}
        significant_weights_min_vol = {symbol: weight for symbol, weight in weights_dict_min_vol.items() if weight > 0.01}
        print(f"Significant weights (>1%): {significant_weights_min_vol}")
        print(f"Sum of weights: {weights_min_vol.sum():.6f}")
        print(f"Objective value (volatility): {obj_val_min_vol:.6f}")
        
        # Evaluate the portfolio
        port_stats_min_vol = evaluate_portfolio(prices_subset, weights_min_vol)
        print(f"Portfolio stats:")
        print(f"  Cumulative Return: {port_stats_min_vol['cum_return']:.4f}")
        print(f"  Average Daily Return: {port_stats_min_vol['avg_daily_ret']:.6f}")
        print(f"  Volatility: {port_stats_min_vol['volatility']:.4f}")
        print(f"  Sharpe Ratio: {port_stats_min_vol['sharpe']:.4f}")
        
        # Optimize maximum Sharpe ratio portfolio
        print("\n2. MAXIMUM SHARPE RATIO PORTFOLIO")
        print("-" * 40)
        weights_max_sharpe, obj_val_max_sharpe = optimize_portfolio(
            prices_subset, 
            portfolio_neg_sharpe
        )
        
        # Format weights for clean display (only show weights > 1%)
        weights_dict_max_sharpe = {symbol: float(weight) for symbol, weight in zip(prices_subset.columns, weights_max_sharpe)}
        significant_weights_max_sharpe = {symbol: weight for symbol, weight in weights_dict_max_sharpe.items() if weight > 0.01}
        print(f"Significant weights (>1%): {significant_weights_max_sharpe}")
        print(f"Sum of weights: {weights_max_sharpe.sum():.6f}")
        print(f"Objective value (negative Sharpe): {obj_val_max_sharpe:.6f}")
        print(f"Actual Sharpe ratio: {-obj_val_max_sharpe:.6f}")
        
        # Evaluate the portfolio
        port_stats_max_sharpe = evaluate_portfolio(prices_subset, weights_max_sharpe)
        print(f"Portfolio stats:")
        print(f"  Cumulative Return: {port_stats_max_sharpe['cum_return']:.4f}")
        print(f"  Average Daily Return: {port_stats_max_sharpe['avg_daily_ret']:.6f}")
        print(f"  Volatility: {port_stats_max_sharpe['volatility']:.4f}")
        print(f"  Sharpe Ratio: {port_stats_max_sharpe['sharpe']:.4f}")
        
        # Optimize maximum return portfolio
        print("\n3. MAXIMUM RETURN PORTFOLIO")
        print("-" * 40)
        weights_max_return, obj_val_max_return = optimize_portfolio(
            prices_subset, 
            portfolio_neg_return
        )
        
        # Format weights for clean display (only show weights > 1%)
        weights_dict_max_return = {symbol: float(weight) for symbol, weight in zip(prices_subset.columns, weights_max_return)}
        significant_weights_max_return = {symbol: weight for symbol, weight in weights_dict_max_return.items() if weight > 0.01}
        print(f"Significant weights (>1%): {significant_weights_max_return}")
        print(f"Sum of weights: {weights_max_return.sum():.6f}")
        print(f"Objective value (negative return): {obj_val_max_return:.6f}")
        print(f"Actual return: {-obj_val_max_return:.6f}")
        
        # Evaluate the portfolio
        port_stats_max_return = evaluate_portfolio(prices_subset, weights_max_return)
        print(f"Portfolio stats:")
        print(f"  Cumulative Return: {port_stats_max_return['cum_return']:.4f}")
        print(f"  Average Daily Return: {port_stats_max_return['avg_daily_ret']:.6f}")
        print(f"  Volatility: {port_stats_max_return['volatility']:.4f}")
        print(f"  Sharpe Ratio: {port_stats_max_return['sharpe']:.4f}")
        
        # Compare portfolios
        print("\n4. PORTFOLIO COMPARISON")
        print("-" * 40)
        print(f"{'Metric':<20} {'Min Vol':<12} {'Max Sharpe':<12} {'Max Return':<12}")
        print("-" * 60)
        print(f"{'Cumulative Return':<20} {port_stats_min_vol['cum_return']:<12.4f} {port_stats_max_sharpe['cum_return']:<12.4f} {port_stats_max_return['cum_return']:<12.4f}")
        print(f"{'Volatility':<20} {port_stats_min_vol['volatility']:<12.4f} {port_stats_max_sharpe['volatility']:<12.4f} {port_stats_max_return['volatility']:<12.4f}")
        print(f"{'Sharpe Ratio':<20} {port_stats_min_vol['sharpe']:<12.4f} {port_stats_max_sharpe['sharpe']:<12.4f} {port_stats_max_return['sharpe']:<12.4f}")
        
        # Step 7: Evaluate 2022 vs 2023
        print("\n" + "="*60)
        print("2022 vs 2023 COMPARISON")
        print("="*60)
        
        try:
            # Load 2023 data for comparison
            df_2023 = load_data(symbols, "2023-01-01", "2023-12-31", data_dir=str(data_dir))
            print(f"Loaded 2023 data with shape: {df_2023.shape}")
            
            # Use the same subset for 2023
            prices_subset_2023 = subset_prices(df_2023, set_b)
            
            # Evaluate portfolios on 2023 data
            print("\nPortfolio Performance on 2023 Data:")
            print("-" * 50)
            
            # Min volatility portfolio on 2023 data
            port_stats_2023_min_vol = evaluate_portfolio(prices_subset_2023, weights_min_vol)
            print(f"Min Vol Portfolio 2023: {port_stats_2023_min_vol}")
            
            # Max Sharpe portfolio on 2023 data
            port_stats_2023_max_sharpe = evaluate_portfolio(prices_subset_2023, weights_max_sharpe)
            print(f"Max Sharpe Portfolio 2023: {port_stats_2023_max_sharpe}")
            
            # Max return portfolio on 2023 data
            port_stats_2023_max_return = evaluate_portfolio(prices_subset_2023, weights_max_return)
            print(f"Max Return Portfolio 2023: {port_stats_2023_max_return}")
            
            # Compare 2022 vs 2023
            print("\n2022 vs 2023 Performance Comparison:")
            print("-" * 50)
            print(f"{'Portfolio':<15} {'Metric':<15} {'2022':<12} {'2023':<12} {'Change':<12}")
            print("-" * 70)
            
            portfolios = [
                ("Min Vol", port_stats_min_vol, port_stats_2023_min_vol),
                ("Max Sharpe", port_stats_max_sharpe, port_stats_2023_max_sharpe),
                ("Max Return", port_stats_max_return, port_stats_2023_max_return)
            ]
            
            for name, stats_2022, stats_2023 in portfolios:
                for metric in ['cum_return', 'volatility', 'sharpe']:
                    val_2022 = stats_2022[metric]
                    val_2023 = stats_2023[metric]
                    change = val_2023 - val_2022
                    print(f"{name:<15} {metric:<15} {val_2022:<12.4f} {val_2023:<12.4f} {change:<12.4f}")
            
            # Try to load SPY for benchmark comparison
            try:
                spy_2022 = load_data(['^GSPC'], "2022-01-01", "2022-12-31", data_dir=str(data_dir))
                spy_2023 = load_data(['^GSPC'], "2023-01-01", "2023-12-31", data_dir=str(data_dir))
                
                print("\nBenchmark (SPY) Comparison:")
                print("-" * 50)
                
                # Compare with SPY
                spy_2022_val = spy_2022['^GSPC']
                spy_2023_val = spy_2023['^GSPC']
                
                # Get portfolio values for comparison
                port_val_2022 = get_portfolio_value(prices_subset, weights_max_sharpe)
                port_val_2023 = get_portfolio_value(prices_subset_2023, weights_max_sharpe)
                
                # Compare with SPY
                comparison_2022 = compare_with_benchmark(port_val_2022, spy_2022_val)
                comparison_2023 = compare_with_benchmark(port_val_2023, spy_2023_val)
                
                print(f"2022 Correlation with SPY: {comparison_2022['correlation']:.4f}")
                print(f"2023 Correlation with SPY: {comparison_2023['correlation']:.4f}")
                print(f"2022 Information Ratio: {comparison_2022['information_ratio']:.4f}")
                print(f"2023 Information Ratio: {comparison_2023['information_ratio']:.4f}")
                
            except Exception as spy_error:
                print(f"Could not load SPY data for benchmark comparison: {spy_error}")
                
        except Exception as e:
            print(f"Could not load 2023 data for comparison: {e}")
        
    except Exception as e:
        print("Load error:", repr(e))

# python optimization_analysis.py --demo toy1d --plot
# python optimization_analysis.py --demo toy2d --plot
if __name__ == "__main__":
    main()
