import yfinance as yf
import pandas as pd
import numpy as np


def load_data(ticker="^NSEI", start="2010-01-01"):

    data = yf.download(
        ticker,
        start=start,
        auto_adjust=True,   # <-- important
        progress=False
    )

    if data.empty:
        raise ValueError("No data downloaded. Check ticker or internet.")

    # Handle MultiIndex columns safely
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Use Close since auto_adjust=True already adjusts it
    data = data[['Close']]
    data.columns = ['price']

    data['log_return'] = np.log(data['price'] / data['price'].shift(1))
    data.dropna(inplace=True)

    return data