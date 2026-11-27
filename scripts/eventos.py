import yfinance as yf, pandas as pd
for tk, ini, fim in (("AXIA3.SA", "2025-12-15", "2025-12-30"), ("LIGT3.SA", "2026-05-13", "2026-05-27"), ("AXIA3.SA", "2017-08-18", "2017-08-25")):
    h = yf.Ticker(tk).history(start=ini, end=fim, auto_adjust=False, actions=True)
    print(tk); print(h[["Open", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]].round(3).to_string()); print()
