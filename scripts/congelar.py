"""Congela os dados usados no trabalho (preços, CDI, NEFIN) em data/."""
import json, sys
import pandas as pd, yfinance as yf
ATIVOS = ["SBSP3","EQTL3","AXIA3","EGIE3","CPFE3","TAEE11","LIGT3","ISAE4","CSMG3","ENGI11"]
t = [a + ".SA" for a in ATIVOS] + ["^BVSP"]
adj = yf.download(t, start="2013-01-01", end="2026-11-26", auto_adjust=True, progress=False)
raw = yf.download(t, start="2013-01-01", end="2026-11-26", auto_adjust=False, progress=False)
px = adj["Close"][t].copy()
px.columns = ATIVOS + ["IBOV"]
px.index.name = "data"
px.round(6).to_csv("data/precos_ajustados.csv")
vol = (raw["Close"] * raw["Volume"])[t[:-1]]
vol.columns = ATIVOS
vol.index.name = "data"
vol.round(0).to_csv("data/volume_financeiro.csv")
cdi = pd.concat([pd.DataFrame(json.load(open(f, encoding="utf-8"))) for f in ("data/cdi_a.json", "data/cdi_b.json")])
cdi["data"] = pd.to_datetime(cdi["data"], dayfirst=True)
cdi["cdi_dia"] = cdi["valor"].astype(float) / 100
cdi[["data", "cdi_dia"]].drop_duplicates("data").to_csv("data/cdi.csv", index=False)
print(px.index.min(), px.index.max(), px.shape, px.isna().sum().to_dict())
print("cdi", cdi.data.min(), cdi.data.max(), len(cdi))
