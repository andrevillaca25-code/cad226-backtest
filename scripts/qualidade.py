import pandas as pd, numpy as np
px = pd.read_csv("data/precos_ajustados.csv", index_col=0, parse_dates=True)
r = px.pct_change()
A = px.columns[:-1]
print("Dias com IBOV ausente:")
for d in px.index[px.IBOV.isna()]:
    print(" ", d.date(), "ativos com retorno !=0:", int((r.loc[d, A].abs() > 1e-9).sum()))
flat = (r[A].abs() < 1e-12).sum(axis=1)
print("Dias com >=8 ativos com retorno zero:", [(d.date(), int(v)) for d, v in flat[flat >= 8].items()])
print("\nRetornos diários |r|>20%:")
x = r[A].stack()
for (d, a), v in x[x.abs() > .20].items():
    print(" ", d.date(), a, f"{v:+.1%}")
print("\nRetorno anualizado e vol por ativo (2013-2026):")
print(pd.DataFrame({"ret_aa": (1 + r[A]).prod() ** (252 / len(r)) - 1, "vol_aa": r[A].std() * np.sqrt(252)}).round(3))
