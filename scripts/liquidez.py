import yfinance as yf, pandas as pd
c = ["ALUP11","AXIA3","AXIA6","CPFE3","CPLE3","CPLE6","CSMG3","EGIE3","ENEV3","ENGI11","EQTL3","ISAE4","LIGT3",
     "SBSP3","SAPR11","SAPR4","TAEE11","AESB3","ENBR3","CESP6","TIET11","NEOE3","AURE3","CMIG3","CMIG4"]
t = [x + ".SA" for x in c]
d = yf.download(t, start="2013-01-01", end="2026-11-27", auto_adjust=False, progress=False)
fin = (d["Close"] * d["Volume"])
out = []
for x in t:
    s = fin[x].dropna() if x in fin else pd.Series(dtype=float)
    p = d["Close"][x].dropna() if x in d["Close"] else pd.Series(dtype=float)
    if len(s) == 0:
        out.append((x, 0, 0, None, None, 0)); continue
    a = s["2013-05-01":"2020-12-31"]
    z = (d["Volume"][x]["2013-05-01":"2026-11-26"] == 0).mean()
    out.append((x, a.mean() / 1e6 if len(a) else 0, s["2025-01-01":].mean() / 1e6, p.index.min().date(), p.index.max().date(), z))
r = pd.DataFrame(out, columns=["ticker", "vol_fin_2013_2020_mi", "vol_fin_2025_26_mi", "ini", "fim", "pct_dias_volume_zero"]).sort_values("vol_fin_2013_2020_mi", ascending=False)
pd.set_option("display.width", 200)
print(r.round(2).to_string(index=False))
nomes = {"SBSP3": "Sabesp", "EQTL3": "Equatorial", "AXIA3": "Axia Energia (ex-Eletrobras)", "EGIE3": "Engie Brasil", "CPFE3": "CPFL Energia",
         "TAEE11": "Taesa", "LIGT3": "Light", "ISAE4": "ISA Energia (ex-CTEEP)", "CSMG3": "Copasa", "ENGI11": "Energisa", "ENEV3": "Eneva",
         "ALUP11": "Alupar", "SAPR11": "Sanepar", "SAPR4": "Sanepar", "CMIG4": "Cemig", "CMIG3": "Cemig", "CPLE3": "Copel", "AURE3": "Auren"}
r["ticker"] = r.ticker.str.replace(".SA", "", regex=False)
r["empresa"] = r.ticker.map(nomes).fillna("")
r[r.vol_fin_2013_2020_mi > 0].round(3).to_csv("data/liquidez_candidatos.csv", index=False)
print("salvo")
