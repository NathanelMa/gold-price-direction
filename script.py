import yfinance as yf
from fredapi import Fred

import pandas as pd
import numpy as np

FRED_API_KEY = "b13947767212a79c889398bac66eb2cc"
filepath_output  = "data.csv"
date_from = "2007-01-01"
date_end  = "2024-01-01"

yf_symbols = {
    # Gold Complex  ---------------------------------------------------------------------
    "GLD":          "GLD",                      # Gold ETF Futures
    "GDX":          "GDX",                      # VanEck Gold Miners ETF
    # Macro: Rates & Bonds --------------------------------------------------------------
    "TLT":          "TLT",                      # 20+ Year US Treasury ETF
    "^TNX":         "TNX",                      # US Bond Rate (10 years)
    # Macro: Risk Sentiment ------------------------------------------------------------
    "^GSPC":        "GSPC",                     # S&P 500 Index
    "^MOVE":        "MOVE",                     # Bond market volatility (rates VIX)
    "^VIX":         "VIX",                      # VIX Index - volatility
    # Micro: Commodities    ------------------------------------------------------------
    "SLV":          "SLV",                      # iShares Silver Trust (Physical ETF)
    "CL=F":         "CL=F",                     # Crude Oil Futures
    "UNG":          "UNG",                      # Natural Gas ETF
    "HG=F":         "HG=F",                     # Copper Futures - global growth proxy
    # "URA":   "URA",                           # Global X Uranium ETF — from 2010
    # Macro: Dollar --------------------------------------------------------------------
    "DX-Y.NYB":     "DXY",                      # US Dollar Index (DXY)
    "EURUSD=X":     "EURUSD",                   # Euro/USD
    "JPY=X":        "JPYUSD",                   # Yen/USD
    "CNY=X":        "CNYUSD",                   # Yuan/USD
}

fred_symbols = {
    # Macro: Monetary Policy & Inflation & Real Yields --------------------------------
    "DFII10":       "DFII10",                   # REAL-YIELD-10Y: real yield — most direct gold driver (daily)
    "DFF":          "DFF",                      # Fed funds rate: Effective Federal Funds Rate (daily)
    "CPIAUCSL":     "CPI",                      # CPI All Urban Consumers, monthly, seasonally adjusted (monthly)
}

yf_columns = {
    "Open":      "open",
    "High":      "high",
    "Low":       "low",
    "Close":     "close",
    "Adj Close": "adj-close",
    "Volume":    "volume",
}




def fetch_fred_series(start: str, end: str) -> dict:
    fred = Fred(api_key=FRED_API_KEY)
    frames = {}
    for symbol, name in fred_symbols.items():
        series = fred.get_series(symbol, observation_start=start, observation_end=end)
        frames[name] = series

    return frames


def fetch_yf_series(start:str, end:str) -> dict:
    series = {}
    for symbol, name in yf_symbols.items():
        raw = yf.download(symbol, start=start, end=end, auto_adjust=False, progress=False)
        if raw.empty:
            continue

        # Flatten MultiIndex columns if present such
        if isinstance(raw.columns, pd.MultiIndex):
            new_columns = []
            for col in raw.columns:
                new_columns.append(col[0])
            raw.columns = new_columns

        # Rename columns: "Adj Close" >> "symbol_adj-close", "High" >> "symbol_high"
        for raw_label in raw.columns.to_list():
            renamed = f"{name}_{yf_columns[raw_label]}"
            series[renamed] = raw[raw_label]

    return series


def build(start:str, end:str, filepath:str):
    yf_d = fetch_yf_series(start=start, end=end)
    fred_d = fetch_fred_series(start=start, end=end)

    D = dict(**yf_d, **fred_d)
    df = pd.DataFrame(D, index=pd.date_range(start=start, end=end, freq="D"))
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    df['CPI'] = df['CPI'].ffill()
    df.to_csv(filepath)

    # Summary report
    dashed = "-" * 60
    requested   = set(fred_symbols.values()).union(set(yf_symbols.values()))
    downloaded  = set([c.split('_')[0] for c in df.columns.to_list()])
    missing     = list(requested.difference(downloaded))
    print(f"Dataframe construct, filepath: {filepath}\n{dashed}\n"
          f"Symbols downloaded successfully ({len(downloaded)}/{len(requested)}):\n"
          f"{downloaded}\n{dashed}\n"
          f"Missing symbols: {len(missing)}\n{dashed}\n"
          f"{missing}\n{dashed}\n"
          f"{df.info()}")
    return df


if __name__ == "__main__":
    build(start=date_from, end=date_end, filepath=filepath_output)
