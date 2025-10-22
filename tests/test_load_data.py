import pandas as pd
from pathlib import Path
from optimization_analysis import load_data

def test_load_data_basic():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    symbols = ["AAPL", "MSFT"]
    df = load_data(symbols, "2022-01-01", "2022-12-31", data_dir=str(data_dir))
    # Expected columns
    assert list(df.columns) == symbols
    # Date range inclusive
    assert df.index.min() >= pd.to_datetime("2022-01-01")
    assert df.index.max() <= pd.to_datetime("2022-12-31")
    # No NaNs after alignment
    assert not df.isna().any().any()
    # Non-empty
    assert len(df) > 0
