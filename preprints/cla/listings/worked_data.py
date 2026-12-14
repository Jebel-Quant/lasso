import numpy as np
import pandas as pd
from cvxcla import CLA

returns = pd.read_parquet("data/sp500_pct_returns.parquet")
mu = 252 * returns.mean().to_numpy()
Sigma = 252 * returns.cov().to_numpy()

tech = ["AAPL", "MSFT", "NVDA", "GOOGL", "META",
        "AMZN", "AVGO", "ORCL", "ADBE", "CRM"]
in_tech = returns.columns.isin(tech).astype(float)
