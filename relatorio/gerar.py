"""Gera o relatório (PDF, formatação inspirada na ABNT NBR 14724) a partir de resultados/ gravados pelo notebook.

Nenhum número do texto é digitado à mão. Uso: python relatorio/gerar.py (requer Microsoft Edge ou Chrome).
"""
import base64
import io
import json
import shutil
import subprocess
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "resultados"
AZUL, DOURADO, CINZA, CLARO = "#060C36", "#AE9078", "#8C8C8C", "#C9CEDF"
plt.rcParams.update({"figure.dpi": 190, "font.family": "Arial", "font.size": 8.5, "text.color": "#000000", "axes.labelcolor": "#000000",
                     "xtick.color": "#333333", "ytick.color": "#333333", "axes.edgecolor": "#666666", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": .6, "axes.titlesize": 9,
                     "axes.titlelocation": "left", "legend.frameon": False})


def n(x, casas=2, pct=False) -> str:
    """Número no formato brasileiro."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x * (100 if pct else 1):,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".").replace("-", "−")
    return s + ("%" if pct else "")


def data_br(d) -> str:
    return pd.Timestamp(d).strftime("%d/%m/%Y")


def imagem(fig) -> str:
    b = io.BytesIO()
    fig.tight_layout()
    fig.savefig(b, format="png")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}">'


def tabela(cab, linhas, classe="") -> str:
    h = "".join(f"<th>{c}</th>" for c in cab)
    corpo = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in l) + "</tr>" for l in linhas)
    return f'<table class="{classe}"><thead><tr>{h}</tr></thead><tbody>{corpo}</tbody></table>'


FONTE_PADRAO = "Elaborado pelo autor (2026), com dados do yfinance, do Banco Central e do NEFIN."


def fig_(num, titulo, img, fonte=FONTE_PADRAO):
    return f'<figure><p class="tit">Figura {num} – {titulo}</p>{img}<p class="fonte">Fonte: {fonte}</p></figure>'


def tab_(num, titulo, t, fonte=FONTE_PADRAO, nota=""):
    nota = f'<p class="fonte">Nota: {nota}</p>' if nota else ""
    return f'<div class="tabela"><p class="tit">Tabela {num} – {titulo}</p>{t}<p class="fonte">Fonte: {fonte}</p>{nota}</div>'


pct = FuncFormatter(lambda v, _: f"{v * 100:.0f}%".replace(".", ","))
virg = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

# ---------------------------------------------------------------- leitura dos resultados do notebook
resumo = json.loads((RES / "resumo.json").read_text(encoding="utf-8"))
diario = pd.read_csv(RES / "retornos_diarios.csv", index_col=0, parse_dates=True)
pesos = pd.read_csv(RES / "pesos.csv", parse_dates=["data"])
prev = pd.read_csv(RES / "previsoes.csv", parse_dates=["data"])
risco = pd.read_csv(RES / "avaliacao_risco.csv")
painel = pd.read_csv(RES / "painel.csv", index_col=0)
custos = pd.read_csv(RES / "sensibilidade_custos.csv", index_col=0)
ablacao = pd.read_csv(RES / "ablacao_risco.csv")
precisao = pd.read_csv(RES / "precisao_modelos.csv", index_col=[0, 1])
grade = pd.read_csv(RES / "grade_validacao.csv")
pesos_ens = pd.read_csv(RES / "pesos_ensemble.csv", index_col=0, parse_dates=True)
liquidez = pd.read_csv(RAIZ / "data" / "liquidez_candidatos.csv")

ATIVOS = [c for c in pesos.columns if c not in ("data", "estrategia")]
ESTR = [e for e in painel.index if e != "Ibovespa"]
DEC_T = pd.to_datetime(resumo["dec_teste"])
DEC_V = pd.to_datetime(resumo["dec_val"])
ini_t, fim_t = diario.index[0], diario.index[-1]
anos = len(diario) / 252
cdi_aa = (1 + diario.CDI).prod() ** (1 / anos) - 1
P = painel.to_dict("index")
lam_t = {pd.Timestamp(k): v for k, v in resumo["lambdas"].items() if pd.Timestamp(k) >= DEC_T[0]}
PR = {(b, m): precisao.loc[(b, m)].to_dict() for b, m in precisao.index}
tg = pesos[pesos.estrategia == "Tangente (IA)"].set_index("data")[ATIVOS]
n_light = int((tg["LIGT3"] >= .9).sum())
anual = (1 + diario.drop(columns="CDI")).groupby(diario.index.year).prod() - 1
ab = ablacao.set_index(["estratégia", "estimador"])
rk = risco.groupby(["bloco", "estimador"])[["QLIKE", "vol. realizada mín. var. (%)"]].mean()
EST_ORD = ["Amostral 252d (aula)", "Ledoit-Wolf", "EWMA", "GARCH + Ledoit-Wolf"]
MOD = ["XGBoost", "SVR", "LSTM", "Ensemble", "Média histórica"]

# dados de mercado com a mesma limpeza do notebook (caracterização do universo antes do teste)
px = pd.read_csv(RAIZ / "data" / "precos_ajustados.csv", index_col=0, parse_dates=True).drop(pd.to_datetime(resumo["fantasmas"]))
r_pre = px[ATIVOS].pct_change().loc["2014-01-01":"2020-12-31"]
corr_pre = r_pre.corr()
vol_pre = r_pre.std() * np.sqrt(252)
corr_media = corr_pre.where(~np.eye(len(ATIVOS), dtype=bool)).stack().mean()

# ---------------------------------------------------------------- figuras
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.35), width_ratios=[1.25, 1])
a1.imshow(corr_pre.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("c", ["#FFFFFF", AZUL]), vmin=0, vmax=1)
for (i, j), v in np.ndenumerate(corr_pre.values):
    if i != j:
        a1.text(j, i, f"{v:.2f}".replace(".", ",")[1:], ha="center", va="center", fontsize=5.2, color="white" if v > .55 else "#000000")
a1.set_xticks(range(len(ATIVOS)), ATIVOS, rotation=90, fontsize=6.5)
a1.set_yticks(range(len(ATIVOS)), ATIVOS, fontsize=6.5)
a1.grid(False)
a1.set_title("(a) Correlação dos retornos diários")
o = vol_pre.sort_values()
a2.barh(o.index, o.values * 100, color=[DOURADO if t in ("LIGT3", "AXIA3") else AZUL for t in o.index], height=.65)
for k, v in enumerate(o.values):
    a2.text(v * 100 + .6, k, n(v * 100, 0), va="center", fontsize=6.5)
a2.set_title("(b) Volatilidade anualizada (%)")
a2.tick_params(axis="y", labelsize=6.5)
a2.grid(axis="y", visible=False)
a2.set_xlim(0, o.max() * 118)
F_UNIV = imagem(fig)

fig, ax = plt.subplots(figsize=(6.6, 1.55))
d0 = pd.Timestamp("2014-01-09")
ax.plot([d0, DEC_T[-1]], [3, 3], lw=6, color=CLARO, solid_capstyle="butt")
ax.text(d0, 3.42, "treino em janela expansiva, re-estimado a cada decisão, só com alvos já conhecidos", fontsize=6.8)
ax.scatter(DEC_V, [2] * len(DEC_V), s=16, color=DOURADO, zorder=3)
ax.text(DEC_V[0], 2.38, f"validação: {len(DEC_V)} decisões (escolhas de modelo e de risco)", fontsize=6.8)
ax.scatter(DEC_T, [1] * len(DEC_T), s=16, color=AZUL, zorder=3)
ax.text(DEC_T[0], 1.38, f"teste: {len(DEC_T)} decisões trimestrais, avaliado uma única vez", fontsize=6.8)
ax.plot([ini_t, fim_t], [.2, .2], lw=6, color=AZUL, solid_capstyle="butt")
ax.text(ini_t, .55, "retornos fora da amostra", fontsize=6.8)
ax.set_yticks([3, 2, 1, .2], ["Treino", "Validação", "Teste", "Carteiras"])
ax.set_ylim(-.3, 3.9)
ax.grid(axis="y", visible=False)
F_TEMPO = imagem(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.0))
x = np.arange(len(EST_ORD))
rot = ["Amostral\n(aula)", "Ledoit-\nWolf", "EWMA", "GARCH +\nLW"]
for k, (b, cor) in enumerate((("validação", DOURADO), ("teste", AZUL))):
    a1.bar(x + (k - .5) * .38, [rk.loc[(b, e), "QLIKE"] for e in EST_ORD], .38, color=cor, label=b)
a1.set_xticks(x, rot, fontsize=6.8)
a1.set_title("(a) Perda QLIKE média (menor é melhor)")
a1.yaxis.set_major_formatter(virg)
a1.legend(fontsize=7)
tv = [ab.loc[("Mínima variância", e), "Turnover a.a. (%)"] for e in EST_ORD]
a2.bar(x, tv, .55, color=[CINZA, AZUL, CINZA, CINZA])
for k, v in enumerate(tv):
    a2.text(k, v + 6, n(v, 0) + "%", ha="center", fontsize=6.8)
a2.set_xticks(x, rot, fontsize=6.8)
a2.set_ylim(0, max(tv) * 1.15)
a2.set_title("(b) Turnover anual da mínima variância no teste (%)")
F_RISCO = imagem(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.0))
mods = MOD[:-1]
x = np.arange(len(mods))
for k, (b, cor) in enumerate((("validação", DOURADO), ("teste", AZUL))):
    a1.bar(x + (k - .5) * .38, [PR[(b, m)]["R² fora da amostra (%)"] for m in mods], .38, color=cor, label=b)
    a2.bar(x + (k - .5) * .38, [PR[(b, m)]["IC médio (Spearman)"] for m in mods], .38, color=cor, label=b)
for ax, t in ((a1, "(a) R² fora da amostra contra a média histórica (%)"), (a2, "(b) IC médio: acerto da ordenação entre ativos")):
    ax.axhline(0, color="#000000", lw=.8)
    ax.set_xticks(x, mods, fontsize=7)
    ax.set_title(t, fontsize=8.5)
    ax.yaxis.set_major_formatter(virg)
a1.legend(fontsize=7)
F_IA = imagem(fig)

ESTILO = {"1/N": (AZUL, "-", 1.6), "Mínima variância": ("#4A5A9C", "--", 1.2), "Volatility Timing": (CINZA, "-", .9), "HRP": (CINZA, ":", 1.1),
          "Reward-to-Risk (IA)": (DOURADO, "--", 1.1), "Tangente (IA)": (DOURADO, "-", 1.4), "Tangente BL (IA encolhida)": ("#7FA0D9", "-", 1.2),
          "Ibovespa": ("#000000", ":", 1.1)}
fig, ax = plt.subplots(figsize=(6.6, 2.45))
for e, (cor, ls, lw) in ESTILO.items():
    ax.plot(diario.index, (1 + diario[e]).cumprod(), color=cor, ls=ls, lw=lw, label=e)
ax.plot(diario.index, (1 + diario.CDI).cumprod(), color=CINZA, ls="-.", lw=1, label="CDI")
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",") if round(v * 10) % 5 == 0 else ""))
ax.legend(ncol=3, fontsize=6.5, loc="upper left")
ax.set_ylabel("valor de R$ 1 (escala log)")
F_ACUM = imagem(fig)

fig, eixos = plt.subplots(1, 2, figsize=(6.8, 2.25), sharey=True)
cores_ativos = dict(zip(ATIVOS, plt.get_cmap("tab10").colors))
for ax, e, t in zip(eixos, ["Tangente (IA)", "Tangente BL (IA encolhida)"], ["(a) Tangente com as previsões da IA", "(b) Tangente com as previsões encolhidas"]):
    w = pesos[pesos.estrategia == e].set_index("data")[ATIVOS]
    base_ = np.zeros(len(w))
    for a in ATIVOS:
        ax.bar(range(len(w)), w[a], bottom=base_, width=.85, color=cores_ativos[a], label=a, lw=0)
        base_ += w[a].to_numpy()
    ax.set_xticks(range(0, len(w), 4), [d.strftime("%m/%Y") for d in w.index[::4]], fontsize=6.5)
    ax.set_title(t, fontsize=8.5)
    ax.yaxis.set_major_formatter(pct)
    ax.grid(axis="x", visible=False)
eixos[1].legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=6.3)
F_PESOS = imagem(fig)

# ---------------------------------------------------------------- tabelas
SIT = {"selecionada": "selecionada", "fora": "fora das 10 primeiras", "lab": "excluída (usada no laboratório)", "curto": "excluída (série desde 2017)"}
liq = liquidez.copy()
liq["sit"] = np.where(liq.ticker.isin(ATIVOS), "selecionada", np.where(liq.ticker.str.startswith("CMIG"), "lab",
             np.where(liq.ini > "2013-05-01", "curto", "fora")))
corte = int(np.flatnonzero(liq.ticker.isin(ATIVOS))[-1]) + 2          # mostra até o primeiro candidato depois do último selecionado
resto = liq.iloc[corte:]
T_LIQ = tabela(["Código", "Empresa", "Volume médio 2013–2020 (R$ mi/dia)", "Situação"],
               [[f"<b>{r.ticker}</b>" if r.ticker in ATIVOS else r.ticker, r.empresa, n(r.vol_fin_2013_2020_mi, 1), SIT[r.sit]] for r in liq.iloc[:corte].itertuples()], "mini texto")

T_DADOS = tabela(["Problema", "Evidência", "Tratamento"], [
    ["Feriado registrado como pregão", f"{len(resumo['fantasmas'])} dias com preço repetido em todos os ativos (ex.: 07/09/2017 e 25/12/2017)", "Dia removido"],
    ["Evento societário não ajustado", "AXIA3 cai 22,5% em 22/12/2025, primeiro pregão após a bonificação em ações preferenciais", "Retorno da abertura ao fechamento do dia (−2,6%)"],
    ["Movimentos extremos reais", "Pregão de 26/10/2026, após a eleição, e Light em 20/05/2026, após o anúncio de aumento de capital", "Mantidos"],
    ["Fatores do NEFIN defasados", f"Série disponível até {data_br(resumo['fim_nefin'])}", "Alfa NEFIN estimado até essa data"]], "texto")

T_ESTR = tabela(["Estratégia", "Usa Σ", "Usa previsão", "Regra"], [
    ["1/N", "não", "não", "pesos iguais"],
    ["Mínima variância", "sim", "não", "menor variância, sem venda a descoberto"],
    ["Volatility Timing", "variâncias", "não", "peso proporcional a 1/σ², η = 1"],
    ["HRP", "sim", "não", "agrupamento hierárquico e bisseção recursiva"],
    ["Reward-to-Risk (IA)", "variâncias", "sim", "peso proporcional a max(0, Q)/σ², η = 1"],
    ["Tangente (IA)", "sim", "sim", "máximo Sharpe com μ = Q, sem encolhimento"],
    ["Tangente BL (IA encolhida)", "sim", "sim", "máximo Sharpe com μ = (1 − λ)π + λQ"]], "texto")


def linha_risco(e):
    return [e, n(rk.loc[("validação", e), "QLIKE"], 3), n(rk.loc[("teste", e), "QLIKE"], 3),
            n(rk.loc[("validação", e), "vol. realizada mín. var. (%)"], 2), n(rk.loc[("teste", e), "vol. realizada mín. var. (%)"], 2),
            n(ab.loc[("Mínima variância", e), "Turnover a.a. (%)"], 0)]


T_RISCO = tabela(["Estimador", "QLIKE, validação", "QLIKE, teste", "Vol. da mín. var., validação (%)", "Vol. da mín. var., teste (%)", "Turnover da mín. var., teste (%)"],
                 [linha_risco(e) for e in EST_ORD], "mini")
T_PREV = tabela(["Modelo", "Bloco", "RMSE (p.p.)", "MAE (p.p.)", "R² fora da amostra (%)", "Acerto do sinal (%)", "IC médio"],
                [[m if b == "validação" else "", b, n(PR[(b, m)]["RMSE (p.p.)"], 1), n(PR[(b, m)]["MAE (p.p.)"], 1), n(PR[(b, m)]["R² fora da amostra (%)"], 1),
                  n(PR[(b, m)]["acerto do sinal (%)"], 0), n(PR[(b, m)]["IC médio (Spearman)"], 3)] for m in MOD for b in ("validação", "teste")], "mini")


def alfa_txt(a, p):
    if np.isnan(a):
        return "–"
    return f"{n(a, 1)}{'*' if p < .05 else ''} ({n(p, 2)})"


def ic_txt(e):
    lo, hi = P[e]["ΔSharpe vs 1/N, IC 2,5%"], P[e]["ΔSharpe vs 1/N, IC 97,5%"]
    return "–" if np.isnan(lo) else f"{n(lo, 2)} a {n(hi, 2)}"


T_DES = tabela(["Estratégia", "Ret. a.a. (%)", "Vol. a.a. (%)", "Sharpe", "Queda máx. (%)", "CVaR 95% (%)", "Turnover a.a. (%)", "Alfa CAPM (p)", "Alfa NEFIN (p)", "ΔSharpe vs 1/N, IC 95%"],
               [[e, n(P[e]["Retorno a.a. (%)"], 1), n(P[e]["Volatilidade a.a. (%)"], 1), n(P[e]["Sharpe"], 2), n(P[e]["Max drawdown (%)"], 1), n(P[e]["CVaR 95% diário (%)"], 2),
                 n(P[e]["Turnover a.a. (%)"], 0), alfa_txt(P[e]["Alfa CAPM a.a. (%)"], P[e]["p CAPM"]), alfa_txt(P[e]["Alfa NEFIN a.a. (%)"], P[e]["p NEFIN"]), ic_txt(e)]
                for e in painel.index], "mini")
T_CUSTO = tabela(["Estratégia", "N efetivo médio", "Maior peso médio (%)"] + [f"Sharpe, c = {c.replace('.', ',')}" for c in custos.columns],
                 [[e, n(P[e]["N efetivo médio"], 1), n(P[e]["Peso máximo médio (%)"], 0)] + [n(custos.loc[e, c], 3) for c in custos.columns] for e in ESTR], "mini")

# ---------------------------------------------------------------- números usados no texto
tz, um, mv, bl, rr, ib = (P[k] for k in ("Tangente (IA)", "1/N", "Mínima variância", "Tangente BL (IA encolhida)", "Reward-to-Risk (IA)", "Ibovespa"))
signif = [e for e in ESTR if e != "1/N" and (P[e]["ΔSharpe vs 1/N, IC 2,5%"] > 0 or P[e]["ΔSharpe vs 1/N, IC 97,5%"] < 0)]
alfa_sig = [e for e in ESTR if P[e]["p CAPM"] < .05 or P[e]["p NEFIN"] < .05]
assert not signif and not alfa_sig, "o texto supõe nenhuma diferença significativa: revisar"
lam_med, lam_max = np.mean(list(lam_t.values())), max(lam_t.values())
xg_t, en_t, mh_t = PR[("teste", "XGBoost")], PR[("teste", "Ensemble")], PR[("teste", "Média histórica")]
xg_v, en_v = PR[("validação", "XGBoost")], PR[("validação", "Ensemble")]
pe0 = pesos_ens.loc[DEC_T[0]]
ret_2023 = anual.loc[2023, "Tangente (IA)"]
um_2023 = anual.loc[2023, "1/N"]
cit = lambda *a: "(" + "; ".join(a) + ")"
n_rec = len({r[0] for r in resumo["recursos"]})
assert all(r[1] != "Tangente BL (IA encolhida)" for r in resumo["recursos"]), "texto supõe contingência só em RRT e tangente"
abaixo_ib = [e for e in ESTR if P[e]["Retorno a.a. (%)"] <= ib["Retorno a.a. (%)"]]
assert abaixo_ib == ["Reward-to-Risk (IA)"], abaixo_ib
abaixo_tz = [P[e]["Retorno a.a. (%)"] for e in ESTR if e not in ("Tangente (IA)", "Reward-to-Risk (IA)")]
cfg = resumo["cfg"]
n_tr = list(resumo["n_treino"].values())
# afirmações do texto conferidas contra os números (falha se uma nova execução mudar a conclusão)
q = lambda b, e: rk.loc[(b, e), "QLIKE"]
vmv = lambda b, e: rk.loc[(b, e), "vol. realizada mín. var. (%)"]
assert resumo["estimador"] == "Ledoit-Wolf"
assert min(EST_ORD, key=lambda e: q("teste", e)) == "Ledoit-Wolf" and min(EST_ORD, key=lambda e: vmv("teste", e)) == "Ledoit-Wolf"
assert min(EST_ORD, key=lambda e: q("validação", e)) == "GARCH + Ledoit-Wolf" and max(EST_ORD, key=lambda e: vmv("validação", e)) == "GARCH + Ledoit-Wolf"
assert all(max(EST_ORD, key=lambda e: q(b, e)) == "EWMA" for b in ("validação", "teste"))
assert sorted(EST_ORD, key=lambda e: ab.loc[("Mínima variância", e), "Turnover a.a. (%)"]) == ["Ledoit-Wolf", "Amostral 252d (aula)", "GARCH + Ledoit-Wolf", "EWMA"]
for b in ("validação", "teste"):
    assert PR[(b, "XGBoost")]["R² fora da amostra (%)"] > 0 and PR[(b, "SVR")]["R² fora da amostra (%)"] < 0 and PR[(b, "LSTM")]["R² fora da amostra (%)"] < 0
assert xg_t["IC médio (Spearman)"] < 0 and en_t["IC médio (Spearman)"] < 0 < mh_t["IC médio (Spearman)"]
assert PR[("teste", "LSTM")]["R² fora da amostra (%)"] < en_t["R² fora da amostra (%)"] < xg_t["R² fora da amostra (%)"]
assert max(ESTR, key=lambda e: P[e]["Sharpe"]) == "Tangente (IA)" and max(ESTR, key=lambda e: P[e]["Retorno a.a. (%)"]) == "Tangente (IA)"
assert mv["Volatilidade a.a. (%)"] < min(P[e]["Volatilidade a.a. (%)"] for e in ("Volatility Timing", "HRP")) <= max(P[e]["Volatilidade a.a. (%)"] for e in ("Volatility Timing", "HRP")) < um["Volatilidade a.a. (%)"]
assert all(list(custos.loc[e]) == sorted(custos.loc[e], reverse=True) for e in ESTR)
assert all(custos[c].rank().equals(custos.iloc[:, 0].rank()) for c in custos.columns), "ordem das estratégias muda com o custo"
lider = tg.idxmax(axis=1)
d_luz = tg.index[(tg.index.year == 2023) & (tg["LIGT3"] >= .9)][0]
seq = tg.index[tg.index >= d_luz]
fim_luz = next(d for d in seq if lider[d] != "LIGT3")
run_luz = tg.loc[d_luz:fim_luz].iloc[:-1, :]
luz_ret = px.LIGT3[fim_luz] / px.LIGT3[d_luz] - 1
REPO = "https://github.com/andrevillaca25-code/cad226-backtest"
COLAB = "https://colab.research.google.com/github/andrevillaca25-code/cad226-backtest/blob/main/notebooks/CAD226_Backtest_IA.ipynb"
vars_txt = ("retornos de 5, 21, 63, 126 e 252 pregões; volatilidades de 21 e 63 pregões e a razão entre elas; distância à média de 200 pregões; "
            "queda desde o máximo de 252 pregões; beta de 252 pregões; momento relativo ao setor; retornos de 21 e 63 pregões e volatilidade do Ibovespa; "
            "nível do CDI e sua variação em 63 pregões")
SUM = [("n1", "1 INTRODUÇÃO"), ("n1", "2 FUNDAMENTAÇÃO TEÓRICA"), ("n1", "3 DADOS E UNIVERSO DE ATIVOS"), ("n2", "3.1 Critério de seleção"),
       ("n2", "3.2 Fontes e qualidade dos dados"), ("n1", "4 METODOLOGIA"), ("n2", "4.1 Desenho temporal"), ("n2", "4.2 Estimação do risco"),
       ("n2", "4.3 Previsão de retornos com IA"), ("n2", "4.4 Retorno esperado e estratégias"), ("n2", "4.5 Simulação e fricções"),
       ("n1", "5 RESULTADOS"), ("n2", "5.1 Estimadores de risco"), ("n2", "5.2 Modelos de previsão"), ("n2", "5.3 Desempenho das carteiras"),
       ("n2", "5.4 Custos de transação e concentração"), ("n1", "6 GOVERNANÇA, PRESSUPOSTOS E LIMITAÇÕES"), ("n1", "7 CONSIDERAÇÕES FINAIS"), ("n1", "REFERÊNCIAS")]


def montar(pg: dict) -> str:
    return f"""<!doctype html><html lang="pt-br"><meta charset="utf-8"><title>CAD226 - Backtest com IA</title><style>
@page {{ size: A4; margin: 30mm 20mm 20mm 30mm; @top-right {{ content: counter(page); font: 10pt Arial, sans-serif; color: #000; vertical-align: bottom; padding-bottom: 8mm; }} }}
@page sem {{ @top-right {{ content: none; }} }}
body {{ font: 11pt/1.3 Arial, Helvetica, sans-serif; color: #000; margin: 0; text-align: justify; hyphens: auto; }}
.capa, .pre {{ page: sem; }}
.capa {{ height: 245mm; display: flex; flex-direction: column; justify-content: space-between; text-align: center; break-after: page; }}
.capa p {{ margin: 0; text-indent: 0; text-align: center; line-height: 1.5; }}
.pre {{ break-after: page; }}
h1 {{ font-size: 12pt; font-weight: bold; margin: 6mm 0 2.5mm; break-after: avoid; text-align: left; }}
h1.centro {{ text-align: center; margin-top: 0; }}
h2 {{ font-size: 11pt; font-weight: bold; margin: 4mm 0 1.8mm; break-after: avoid; text-align: left; }}
p {{ margin: 0 0 1.5mm; text-indent: 12.5mm; orphans: 3; widows: 3; }}
.sem-recuo, .tit, .fonte, figure p, .resumo p {{ text-indent: 0; }}
ul {{ margin: 0 0 2.5mm 12.5mm; padding-left: 5mm; }} li {{ margin-bottom: 1mm; }}
.resumo p {{ line-height: 1.3; }}
.sumario {{ margin-top: 9mm; }} .sumario div {{ display: flex; margin: 0 0 1.5mm; }} .sumario span.d {{ flex: 1; border-bottom: 1px dotted #000; margin: 0 2mm 1.2mm; }}
.sumario .n1 {{ font-weight: bold; }} .sumario .n2 {{ padding-left: 8mm; }}
figure, .tabela {{ margin: 2.5mm 0 3.5mm; break-inside: avoid; }}
figure img {{ width: 100%; display: block; }}
.tit {{ font-size: 10pt; font-weight: bold; margin: 0 0 1.5mm; text-align: left; }}
.fonte {{ font-size: 9pt; margin: 1.2mm 0 0; text-align: left; line-height: 1.25; }}
table {{ border-collapse: collapse; width: 100%; font-size: 9pt; line-height: 1.25; text-align: center; }}
th {{ background: #f2f2f2; font-weight: bold; border-top: 1pt solid #000; border-bottom: .75pt solid #000; padding: 1.2mm 1mm; }}
td {{ padding: .9mm 1mm; border-bottom: .4pt solid #bfbfbf; font-variant-numeric: tabular-nums; }}
tbody tr:last-child td {{ border-bottom: 1pt solid #000; }}
td:first-child, th:first-child {{ text-align: left; white-space: nowrap; }}
.texto td, .texto th {{ text-align: left; }}
.mini td, .mini th {{ padding: .7mm .5mm; font-size: 8pt; }} .mini td {{ white-space: nowrap; }}
.eq {{ text-indent: 0; text-align: center; margin: 2mm 0 2.5mm; position: relative; }} .eq span {{ position: absolute; right: 0; }}
.refs p {{ text-indent: 0; text-align: left; line-height: 1.12; margin-bottom: 2mm; font-size: 10.5pt; }}
a {{ color: #000; text-decoration: none; }}
.link {{ text-indent: 0; text-align: left; overflow-wrap: anywhere; font-size: 10pt; margin: 1mm 0 2mm; }} .link a {{ color: #1a3d8f; text-decoration: underline; }}
</style><body>

<section class="capa">
<div><p><b>UNIVERSIDADE FEDERAL DE MINAS GERAIS</b></p><p>Faculdade de Ciências Econômicas</p><p>Departamento de Ciências Administrativas</p>
<p style="margin-top:6mm">CAD226 – Finanças Computacionais e Big Data</p><p>Prof. Robert Aldo Iquiapaza</p></div>
<div><p style="font-size:12pt"><b>ATIVIDADE: BACKTEST AVANÇADO E SELEÇÃO DE MODELOS DE IA</b></p>
<p style="margin-top:5mm;font-size:12pt"><b>Previsões de inteligência artificial melhoram a alocação de carteiras?<br>Backtest trimestral com dez ações de energia elétrica e saneamento da B3</b></p></div>
<div><p>André Miranda Villaça</p></div>
<div><p class="link" style="text-align:center"><b>Notebook no Google Colab:</b><br><a href="{COLAB}">{COLAB}</a></p></div>
<div><p>Belo Horizonte</p><p>Novembro de 2026</p></div>
</section>

<section class="pre resumo">
<h1 class="centro">RESUMO</h1>
<p>Este trabalho avalia, fora da amostra, sete estratégias de alocação aplicadas às dez ações de energia elétrica e saneamento mais negociadas da B3 entre 2013 e 2020. O risco é estimado por encolhimento de Ledoit-Wolf, escolhido na validação entre três alternativas ao estimador amostral da aula, e o excesso de retorno dos 63 pregões seguintes é previsto por XGBoost, SVR e LSTM, combinados em um <i>ensemble</i> ponderado pelo erro passado. As previsões entram nas carteiras diretamente ou encolhidas em direção ao equilíbrio, com confiança igual ao R² fora da amostra já obtido. O teste vai de {data_br(ini_t)} a {data_br(fim_t)}, com {len(DEC_T)} rebalanceamentos trimestrais e custo de 0,15% sobre o <i>turnover</i>. Entre os três modelos, só o XGBoost superou a média histórica na previsão (R² de {n(xg_t["R² fora da amostra (%)"], 1)}% no teste), mas nenhum modelo acertou a ordenação entre os ativos, que é o que importa para uma carteira sempre investida no setor. Nenhuma estratégia teve índice de Sharpe estatisticamente diferente do 1/N nem alfa significativo. A mínima variância reduziu a volatilidade de {n(um["Volatilidade a.a. (%)"], 1)}% para {n(mv["Volatilidade a.a. (%)"], 1)}% ao ano e a queda máxima de {n(-um["Max drawdown (%)"], 1)}% para {n(-mv["Max drawdown (%)"], 1)}%. A carteira tangente com as previsões sem encolhimento teve o maior Sharpe ({n(tz["Sharpe"], 2)}), mas manteve em média {n(tz["Peso máximo médio (%)"], 0)}% em um único ativo e chegou a cair {n(-tz["Max drawdown (%)"], 0)}%; seu resultado vem, em grande parte, de uma aposta na Light em 2023.</p>
<p style="margin-top:3mm"><b>Palavras-chave:</b> otimização de carteiras; <i>backtest</i>; aprendizado de máquina; Black-Litterman; setor elétrico.</p>
<div class="sumario"><h1 class="centro">SUMÁRIO</h1>
{"".join(f'<div class="{c}"><span>{t}</span><span class="d"></span><span>{pg.get(t, "")}</span></div>' for c, t in SUM)}
</div></section>

<h1>1 INTRODUÇÃO</h1>
<p>A otimização de carteiras depende de estimativas do retorno esperado e do risco dos ativos, e os erros dessas estimativas costumam anular os ganhos prometidos pela teoria {cit("MICHAUD, 1998", "DEMIGUEL; GARLAPPI; UPPAL, 2009")}. Este trabalho verifica se previsões de modelos de inteligência artificial (IA) e estimadores de risco alternativos melhoram a alocação em um universo diferente do usado no laboratório da disciplina: as dez ações de energia elétrica e saneamento mais negociadas da B3.</p>
<p>O <i>pipeline</i> atende aos cinco itens da atividade, tratados nas seções 3 a 6. O notebook, já executado, pode ser aberto e rodado no Google Colab pelo link abaixo; o código e os dados estão em <a href="{REPO}">{REPO}</a>.</p>
<p class="link"><b>Notebook no Google Colab:</b> <a href="{COLAB}">{COLAB}</a></p>

<h1>2 FUNDAMENTAÇÃO TEÓRICA</h1>
<p>No modelo de Markowitz (1952), a carteira ótima depende do vetor de retornos esperados e da matriz de covariância. Erros nos retornos esperados pesam muito mais que erros nas variâncias e covariâncias {cit("CHOPRA; ZIEMBA, 1993")}, e o otimizador tende a concentrar a carteira justamente nos ativos cujo retorno foi superestimado, o que levou Michaud (1998) a chamá-lo de "maximizador de erros". DeMiguel, Garlappi e Uppal (2009) mostraram que nenhum de catorze modelos de otimização superou de forma consistente a regra ingênua 1/N fora da amostra.</p>
<p>Duas respostas a esse problema são testadas aqui. A primeira dispensa ou reduz o uso do retorno esperado: <i>Volatility Timing</i> e <i>Reward-to-Risk Timing</i> evitam a inversão da matriz de covariância {cit("KIRBY; OSTDIEK, 2012")}, com evidência favorável no mercado brasileiro {cit("IQUIAPAZA; VAZ; BORGES, 2016")}, e o <i>Hierarchical Risk Parity</i> (HRP) distribui o risco por agrupamento hierárquico {cit("LÓPEZ DE PRADO, 2016")}. A segunda encolhe as previsões em direção a um ponto de referência: no modelo de Black e Litterman (1992), o retorno de equilíbrio funciona como distribuição <i>a priori</i> e as visões do gestor entram com peso proporcional à confiança nelas.</p>
<p>Para o risco, o GARCH(1,1) captura o agrupamento de volatilidade {cit("BOLLERSLEV, 1986")}, a média móvel exponencial (EWMA) pondera mais as observações recentes {cit("J.P. MORGAN; REUTERS, 1996")} e o encolhimento de Ledoit e Wolf (2004) aproxima a matriz amostral de uma estrutura simples. Para a previsão, foram usados XGBoost {cit("CHEN; GUESTRIN, 2016")}, SVR {cit("DRUCKER <i>et al.</i>, 1997")} e LSTM {cit("HOCHREITER; SCHMIDHUBER, 1997")}, contra a média histórica, difícil de superar na previsão de retornos {cit("CAMPBELL; THOMPSON, 2008")}.</p>

<h1>3 DADOS E UNIVERSO DE ATIVOS</h1>
<h2>3.1 Critério de seleção</h2>
<p>O setor de utilidades públicas tem receitas reguladas, perfil defensivo e forte sensibilidade aos juros, e é totalmente diferente do exemplo da aula, que tinha só uma empresa do setor (Cemig). O critério foi definido antes de qualquer teste: entre as empresas de energia elétrica e saneamento com cotação no yfinance, as dez de maior volume financeiro médio diário entre maio de 2013 e dezembro de 2020, com histórico completo desde 2013 e excluída a Cemig. A liquidez é medida antes do período de teste, para que a própria escolha do universo não use informação futura (Tabela 1).</p>
{tab_(1, "Ranking de liquidez dos candidatos e universo selecionado", T_LIQ, "Elaborado pelo autor (2026), com dados do yfinance.", f"em negrito, os dez ativos selecionados; outros {len(resto)} candidatos ({', '.join(resto.ticker)}) negociaram menos de R$ {n(resto.vol_fin_2013_2020_mi.max(), 1)} milhões por dia. A Axia Energia e a ISA Energia aparecem com os códigos atuais; antes eram Eletrobras (ELET3) e CTEEP (TRPL4).")}
<p>A regra incluiu a Light, que esteve em recuperação judicial entre 2023 e 2026. Isso reduz o viés de sobrevivência, mas não o elimina: empresas que deixaram a bolsa, como EDP Energias do Brasil, AES Tietê e CESP, não têm dados no yfinance e não puderam disputar o ranking.</p>
<h2>3.2 Fontes e qualidade dos dados</h2>
<p>Os preços diários, ajustados por proventos e desdobramentos, vêm do yfinance, de 02/01/2013 a {data_br(fim_t)}. O CDI diário, usado como taxa livre de risco, vem do Banco Central (série 12 do SGS), e os fatores de risco (mercado, tamanho, valor, momento e iliquidez) vêm do NEFIN/USP. Todos os arquivos foram congelados no repositório, para que os números sejam reproduzíveis. A Tabela 2 resume os problemas encontrados.</p>
{tab_(2, "Problemas de qualidade dos dados e tratamento adotado", T_DADOS, "Elaborado pelo autor (2026), com dados do yfinance, do NEFIN e da B3 (2025).")}
{fig_(1, "Correlação e volatilidade dos ativos antes do teste (2014–2020)", F_UNIV, "Elaborado pelo autor (2026), com dados do yfinance.")}
<p>A correlação média entre os pares foi de {n(corr_media, 2)} antes do teste (Figura 1). Por ser um único setor, os ganhos de diversificação são limitados e a estimação das covariâncias pesa mais. As volatilidades vão de {n(vol_pre.min() * 100, 0)}% a {n(vol_pre.max() * 100, 0)}% ao ano: Light e Axia (então Eletrobras) destoam do restante do setor.</p>

<h1>4 METODOLOGIA</h1>
<h2>4.1 Desenho temporal</h2>
<p>As decisões ocorrem a cada 63 pregões, no fechamento (Figura 2). A primeira carteira do teste é montada em {data_br(DEC_T[0])} e passa a valer no pregão seguinte. As {len(DEC_V)} decisões anteriores, de {data_br(DEC_V[0])} a {data_br(DEC_V[-1])}, formam a validação, usada apenas para escolher hiperparâmetros e o estimador de risco. O teste tem {len(DEC_T)} decisões e foi avaliado uma única vez.</p>
{fig_(2, "Desenho temporal da validação e do teste", F_TEMPO, "Elaborado pelo autor (2026).")}
<p>Em cada decisão, os modelos são re-treinados apenas com observações cujo alvo já era conhecido. Como o alvo é o retorno dos 63 pregões seguintes, há um expurgo (<i>purge</i>) de 63 pregões entre o fim do treino e a decisão; sem ele, o treino usaria retornos que ainda não ocorreram. Para reduzir a redundância entre alvos vizinhos, usa-se uma observação por semana, o que dá de {n(min(n_tr), 0)} a {n(max(n_tr), 0)} pares ativo-data no treino. Um teste automático no notebook troca todo o futuro de uma decisão por ruído e confirma que as variáveis e os alvos de treino não mudam.</p>
<h2>4.2 Estimação do risco</h2>
<p>Foram comparados quatro estimadores da matriz de covariância, todos com dados até a decisão: o amostral de 252 pregões, da aula, mantido só como referência; Ledoit-Wolf sobre os mesmos 252 pregões; EWMA com λ = 0,94; e variâncias de GARCH(1,1) com erros <i>t</i> de Student para os 63 pregões seguintes, combinadas com as correlações de Ledoit-Wolf. O estimador das carteiras foi escolhido entre as três alternativas, na validação, pela menor volatilidade realizada da mínima variância nos 63 pregões após cada decisão: o {resumo["estimador"]}. A precisão das volatilidades foi medida pela perda QLIKE {cit("PATTON, 2011")}.</p>
<h2>4.3 Previsão de retornos com IA</h2>
<p>O alvo é o retorno simples acumulado nos 63 pregões seguintes, em excesso ao CDI do mesmo período. O horizonte é igual ao intervalo entre rebalanceamentos; no laboratório, o modelo previa o retorno de um dia, mas a carteira ficava parada por seis meses. As 17 variáveis, conhecidas no fechamento da data, são: {vars_txt}. Os juros entram porque empresas de utilidade pública se comportam, em parte, como renda fixa.</p>
<p>Um único modelo atende aos dez ativos. O XGBoost usa 300 árvores; o SVR, kernel RBF com padronização ajustada só no treino; e a LSTM lê as últimas 12 semanas de variáveis, com média de três sementes. Na validação, pelo RMSE, foram escolhidos profundidade {cfg["XGBoost"]:.0f} no XGBoost (entre 2 e 4), C = {n(cfg["SVR"], 1)} no SVR (entre 0,1 e 1) e {cfg["LSTM"]:.0f} unidades ocultas na LSTM (entre 8 e 32). O <i>ensemble</i> pondera os modelos pelo inverso do erro quadrático médio das previsões já realizadas até cada data. Além de RMSE, MAE e acerto do sinal, mede-se o R² fora da amostra contra a média histórica de cada ativo {cit("CAMPBELL; THOMPSON, 2008")} e o IC, correlação de Spearman entre previsões e retornos dos dez ativos em cada data, que mede o acerto da ordenação.</p>
<h2>4.4 Retorno esperado e estratégias</h2>
<p>As previsões do <i>ensemble</i>, anualizadas (<i>Q<sub>t</sub></i>), são combinadas com o retorno de equilíbrio no espírito de Black e Litterman (1992):</p>
<p class="eq"><i>μ<sub>t</sub></i> = (1 − <i>λ<sub>t</sub></i>) <i>π<sub>t</sub></i> + <i>λ<sub>t</sub> Q<sub>t</sub></i>, &nbsp; com &nbsp; <i>π<sub>t</sub></i> = <i>δ</i> Σ<sub><i>t</i></sub> <i>w</i><sub>eq</sub><span>(1)</span></p>
<p>A expressão (1) é a média <i>a posteriori</i> do Black-Litterman com uma visão por ativo e incerteza das visões Ω = [(1 − <i>λ</i>)/<i>λ</i>] τΣ. A diferença em relação à aula está na calibração: <i>λ<sub>t</sub></i> é o R² fora da amostra do <i>ensemble</i> até a data, limitado ao intervalo [0, 1]. Se a IA não errou menos que a média histórica, <i>λ<sub>t</sub></i> = 0 e a carteira volta ao equilíbrio. Sem dados de capitalização de mercado, o equilíbrio usa pesos iguais (<i>w</i><sub>eq</sub> = 1/N) e <i>δ</i> = 2,5, como no laboratório. A Tabela 3 resume as estratégias. Quando todas as visões eram negativas, a <i>Reward-to-Risk</i> passou a 1/N e a tangente com as previsões da IA passou à mínima variância, o que ocorreu em {n_rec} das {len(DEC_T)} decisões.</p>
<h2>4.5 Simulação e fricções</h2>
<p>A decisão usa dados até o fechamento de <i>t</i>, e a nova carteira vale a partir de <i>t</i>+1. A carteira inicial é comprada a partir do caixa. Entre rebalanceamentos, os pesos variam com os preços; no laboratório ficavam constantes, o que equivale a rebalancear todos os dias sem custo. Em cada rebalanceamento, o <i>turnover</i> é a soma das variações absolutas dos pesos, e o valor da carteira é reduzido em 0,15% do <i>turnover</i>. O <i>Volatility Scaling</i> do laboratório não foi reproduzido porque alavancava a carteira em até duas vezes sem custo de financiamento.</p>
{tab_(3, "Estratégias de alocação comparadas", T_ESTR, "Elaborado pelo autor (2026), com base em DeMiguel, Garlappi e Uppal (2009), Kirby e Ostdiek (2012), López de Prado (2016) e Black e Litterman (1992).", "todas sem venda a descoberto e sem alavancagem; Σ é a matriz de Ledoit-Wolf.")}
<p>Os alfas anualizados vêm do CAPM, contra o Ibovespa, e do modelo de cinco fatores do NEFIN, com erros-padrão de Newey e West (1987) com dez defasagens. A diferença de Sharpe em relação ao 1/N tem intervalo de 95% por <i>bootstrap</i> em blocos circulares de 21 pregões {cit("POLITIS; ROMANO, 1992")}, que preserva a dependência entre dias vizinhos.</p>

<h1>5 RESULTADOS</h1>
<h2>5.1 Estimadores de risco</h2>
{tab_(4, "Precisão dos estimadores de risco", T_RISCO, nota="QLIKE: média sobre ativos e decisões. Volatilidade da mínima variância: média, entre as decisões, da volatilidade anualizada dos 63 pregões seguintes com pesos fixos. Turnover: backtest completo do teste.")}
<p>As diferenças de risco realizado entre os estimadores são pequenas (Tabela 4). Com dez ativos e 252 observações, a matriz amostral já é bem condicionada, e o encolhimento de Ledoit-Wolf a altera pouco. No teste, o Ledoit-Wolf teve a menor perda QLIKE ({n(rk.loc[("teste", "Ledoit-Wolf"), "QLIKE"], 3)}) e a menor volatilidade da mínima variância. O GARCH teve a menor perda QLIKE na validação ({n(rk.loc[("validação", "GARCH + Ledoit-Wolf"), "QLIKE"], 3)}), período que inclui a crise de 2020, mas não no teste, e a mínima variância construída com ele foi a mais volátil na validação. A EWMA teve a maior perda QLIKE nos dois blocos.</p>
<p>A diferença relevante está na estabilidade: com as mesmas regras de carteira, a mínima variância girou {n(ab.loc[("Mínima variância", "Ledoit-Wolf"), "Turnover a.a. (%)"], 0)}% ao ano com Ledoit-Wolf, contra {n(ab.loc[("Mínima variância", "Amostral 252d (aula)"), "Turnover a.a. (%)"], 0)}% com a matriz amostral, {n(ab.loc[("Mínima variância", "GARCH + Ledoit-Wolf"), "Turnover a.a. (%)"], 0)}% com o GARCH e {n(ab.loc[("Mínima variância", "EWMA"), "Turnover a.a. (%)"], 0)}% com a EWMA. Estimadores que reagem mais rápido mudam mais a carteira sem reduzir o risco realizado.</p>
<h2>5.2 Modelos de previsão</h2>
{tab_(5, "Precisão das previsões do excesso de retorno de 63 pregões", T_PREV, nota="R² fora da amostra contra a média histórica de cada ativo no treino; IC: correlação de Spearman entre previsões e retornos dos dez ativos em cada decisão, em média.")}
<p>Só o XGBoost errou menos que a média histórica nos dois blocos, com R² fora da amostra de {n(xg_v["R² fora da amostra (%)"], 1)}% na validação e {n(xg_t["R² fora da amostra (%)"], 1)}% no teste, e acertou o sinal em {n(xg_t["acerto do sinal (%)"], 0)}% das previsões do teste, contra {n(mh_t["acerto do sinal (%)"], 0)}% da média histórica (Tabela 5). SVR e LSTM tiveram R² negativo. O <i>ensemble</i> ficou entre os modelos ({n(en_t["R² fora da amostra (%)"], 1)}% no teste): como o erro é dominado por variações imprevisíveis, os erros quadráticos dos modelos são parecidos e a ponderação quase não os diferencia ({n(pe0["XGBoost"] * 100, 0)}%, {n(pe0["SVR"] * 100, 0)}% e {n(pe0["LSTM"] * 100, 0)}% na primeira decisão do teste). O XGBoost isolado, melhor na validação, teria previsto melhor; a regra de combinação foi mantida porque foi definida antes do teste.</p>
{fig_(3, "Previsão do nível e da ordenação dos retornos, por modelo", F_IA)}
<p>A Figura 3 mostra o ponto central. O R² mede o acerto do nível do retorno, que é em grande parte comum ao setor inteiro; o XGBoost acerta melhor <i>quando</i> o setor vai bem. Uma carteira sempre investida no setor, porém, só aproveita o acerto de <i>qual</i> ativo vai melhor, medido pelo IC. No teste, o IC médio foi negativo no XGBoost ({n(xg_t["IC médio (Spearman)"], 3)}) e no <i>ensemble</i> ({n(en_t["IC médio (Spearman)"], 3)}), enquanto a ordenação pela média histórica teve IC de {n(mh_t["IC médio (Spearman)"], 3)}. Em consequência, a confiança nas visões ficou baixa: <i>λ<sub>t</sub></i> teve média de {n(lam_med, 3)} e máximo de {n(lam_max, 3)} no teste.</p>
<h2>5.3 Desempenho das carteiras</h2>
{tab_(6, f"Desempenho fora da amostra, de {data_br(ini_t)} a {data_br(fim_t)}, líquido de custos", T_DES, nota=f"alfas anualizados em %, com p-valor de Newey-West entre parênteses; * indica significância a 5%. O alfa CAPM do Ibovespa é nulo por construção. Alfa NEFIN até {data_br(resumo['fim_nefin'])}. CVaR: perda média nos 5% piores dias. Sharpe sobre o CDI, que rendeu {n(cdi_aa * 100, 2)}% ao ano no período.")}
<p>Nenhuma estratégia teve índice de Sharpe estatisticamente diferente do 1/N: todos os intervalos de 95% contêm zero (Tabela 6). Nenhum alfa, do CAPM ou do NEFIN, foi significativo. O resultado repete o diagnóstico de DeMiguel, Garlappi e Uppal (2009) em um universo pequeno, de um único setor, com {len(DEC_T)} trimestres de teste. Exceto a <i>Reward-to-Risk</i>, as carteiras renderam mais que o Ibovespa ({n(ib["Retorno a.a. (%)"], 1)}% ao ano), mas, fora a tangente sem encolhimento, ficaram entre {n(min(abaixo_tz), 1)}% e {n(max(abaixo_tz), 1)}% ao ano, perto do CDI ({n(cdi_aa * 100, 2)}%), o que explica os índices de Sharpe baixos.</p>
{fig_(4, "Valor de R$ 1 investido no início do teste, líquido de custos", F_ACUM)}
<p>As estratégias baseadas apenas em risco entregaram o que prometem. A mínima variância reduziu a volatilidade de {n(um["Volatilidade a.a. (%)"], 1)}% para {n(mv["Volatilidade a.a. (%)"], 1)}% ao ano, a queda máxima de {n(-um["Max drawdown (%)"], 1)}% para {n(-mv["Max drawdown (%)"], 1)}% e o CVaR diário de {n(-um["CVaR 95% diário (%)"], 2)}% para {n(-mv["CVaR 95% diário (%)"], 2)}%, com retorno semelhante. <i>Volatility Timing</i> e HRP ficaram entre as duas. Para um investidor avesso a perdas, essa redução de risco é o ganho mais confiável do estudo.</p>
<p>A tangente com as previsões sem encolhimento teve o maior Sharpe ({n(tz["Sharpe"], 2)}) e o maior retorno ({n(tz["Retorno a.a. (%)"], 1)}% ao ano), mas é o caso típico do maximizador de erros (Figuras 4 e 5a). Manteve em média {n(tz["Peso máximo médio (%)"], 0)}% no maior ativo, ficou com 90% ou mais em LIGT3 em {n_light} das {len(DEC_T)} decisões e caiu até {n(-tz["Max drawdown (%)"], 1)}%. Entre {data_br(d_luz)} e {data_br(fim_luz)}, manteve de {n(run_luz["LIGT3"].min() * 100, 0)}% a {n(run_luz["LIGT3"].max() * 100, 0)}% na Light, que subiu {n(luz_ret * 100, 0)}% no período, e a carteira rendeu {n(ret_2023 * 100, 0)}% em 2023, contra {n(um_2023 * 100, 0)}% do 1/N. É uma aposta concentrada em uma empresa em recuperação judicial, que nenhuma política de investimento aceitaria, e não uma habilidade demonstrada: a diferença para o 1/N não é significativa. A <i>Reward-to-Risk</i>, que usa as mesmas previsões, rendeu {n(rr["Retorno a.a. (%)"], 1)}% ao ano, com queda máxima de {n(-rr["Max drawdown (%)"], 1)}%.</p>
{fig_(5, "Pesos em cada rebalanceamento: previsões da IA sem e com encolhimento", F_PESOS)}
<p>Com o encolhimento, a carteira ficou próxima do equilíbrio (Figura 5b), como deveria, dado que a IA não acertou a ordenação. Ainda assim girou {n(bl["Turnover a.a. (%)"], 0)}% ao ano, contra {n(um["Turnover a.a. (%)"], 0)}% do 1/N, e teve Sharpe de {n(bl["Sharpe"], 2)}. Com ativos correlacionados, a otimização amplifica pequenas mudanças no retorno esperado: mesmo com peso médio de {n(lam_med * 100, 1)}% nas visões, os pesos oscilaram a cada trimestre.</p>
<h2>5.4 Custos de transação e concentração</h2>
<p>O custo de transação não muda a ordem das estratégias (Tabela 7). Com rebalanceamento trimestral, mesmo a estratégia de maior giro perde pouco: o Sharpe da tangente com as previsões cai de {n(custos.loc["Tangente (IA)"].iloc[0], 3)} sem custo para {n(custos.loc["Tangente (IA)"].iloc[-1], 3)} com custo de 0,50%. O risco relevante dessas carteiras é a concentração, com N efetivo de {n(tz["N efetivo médio"], 1)} ativos na tangente sem encolhimento, contra {n(bl["N efetivo médio"], 1)} com encolhimento e 10 no 1/N.</p>
{tab_(7, "Concentração das carteiras e índice de Sharpe conforme o custo por unidade de turnover", T_CUSTO, nota="N efetivo = 1/Σw², número equivalente de ativos com peso igual; c = custo proporcional por unidade de turnover.")}

<h1>6 GOVERNANÇA, PRESSUPOSTOS E LIMITAÇÕES</h1>
<p>Os controles adotados para evitar resultados ilusórios foram: universo escolhido com dados anteriores ao teste; hiperparâmetros e estimador de risco escolhidos só na validação, com o teste avaliado uma única vez; expurgo de 63 pregões entre treino e decisão, padronizações estimadas só no treino e teste automático de vazamento; pesos do <i>ensemble</i> e confiança nas visões calculados só com previsões já realizadas; e dados congelados, sementes fixas e regras de contingência registradas quando acionadas.</p>
<p>Os pressupostos são execução no fechamento do dia da decisão, sem impacto de mercado, custo fixo de 0,15% por unidade de <i>turnover</i>, equilíbrio com pesos iguais e CDI como taxa livre de risco. Uma política de investimento real imporia limites de concentração, que teriam impedido as apostas da tangente sem encolhimento.</p>
<p>As principais limitações são: viés de sobrevivência residual, pois empresas que deixaram a bolsa não estão no yfinance; o yfinance não é fonte oficial e deixou de ajustar ao menos um evento societário, corrigido manualmente; um único setor limita a diversificação; {len(DEC_T)} trimestres dão pouco poder estatístico às comparações; os alvos de 63 dias se sobrepõem, o que reduz a informação efetiva do treino; e a mesma validação foi usada para escolher os hiperparâmetros e iniciar o histórico de erros do <i>ensemble</i>. A LSTM pode produzir números ligeiramente diferentes em outra versão do PyTorch; o relatório usa as saídas gravadas no notebook do repositório.</p>

<h1>7 CONSIDERAÇÕES FINAIS</h1>
<p>Para as dez ações de energia elétrica e saneamento mais líquidas da B3, entre 2021 e 2026, nem as previsões de IA nem os estimadores de risco alternativos produziram carteiras estatisticamente superiores ao 1/N. O XGBoost foi o único modelo a superar a média histórica, mas acertou o momento do setor, não a ordenação entre ativos, que é o que uma carteira setorial sempre investida pode aproveitar. Usadas sem encolhimento, as previsões geraram carteiras concentradas, cujo melhor resultado veio de uma única aposta; encolhidas pela confiança medida fora da amostra, levaram a carteira de volta ao equilíbrio. O ganho mais robusto veio do controle de risco: a mínima variância com Ledoit-Wolf reduziu a volatilidade e as perdas extremas sem sacrificar o retorno.</p>
<p>Como continuidade, sugere-se usar as previsões de nível do XGBoost para decidir quanto investir no setor contra o CDI, em vez de como distribuir entre os ativos; ampliar o universo para vários setores, onde a ordenação entre ativos é mais informativa; e incluir limites de concentração na otimização.</p>
<p>Conforme permitido pela disciplina, o Claude (Anthropic) foi utilizado como apoio na escrita do código e deste texto. Os números foram obtidos pela execução do notebook do repositório.</p>

<h1>REFERÊNCIAS</h1><div class="refs">
<p>B3. <b>Ofício Circular 059/2025-VNC</b>: tratamento das posições de balcão e carteiras de índices em virtude do aumento de capital anunciado pela Axia (AXIA). São Paulo, 2025.</p>
<p>BLACK, F.; LITTERMAN, R. Global portfolio optimization. <b>Financial Analysts Journal</b>, v. 48, n. 5, p. 28-43, 1992.</p>
<p>BOLLERSLEV, T. Generalized autoregressive conditional heteroskedasticity. <b>Journal of Econometrics</b>, v. 31, n. 3, p. 307-327, 1986.</p>
<p>CAMPBELL, J. Y.; THOMPSON, S. B. Predicting excess stock returns out of sample: can anything beat the historical average? <b>The Review of Financial Studies</b>, v. 21, n. 4, p. 1509-1531, 2008.</p>
<p>CHEN, T.; GUESTRIN, C. XGBoost: a scalable tree boosting system. In: ACM SIGKDD INTERNATIONAL CONFERENCE ON KNOWLEDGE DISCOVERY AND DATA MINING, 22., 2016, San Francisco. <b>Proceedings</b> [...]. New York: ACM, 2016. p. 785-794.</p>
<p>CHOPRA, V. K.; ZIEMBA, W. T. The effect of errors in means, variances, and covariances on optimal portfolio choice. <b>The Journal of Portfolio Management</b>, v. 19, n. 2, p. 6-11, 1993.</p>
<p>DEMIGUEL, V.; GARLAPPI, L.; UPPAL, R. Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy? <b>The Review of Financial Studies</b>, v. 22, n. 5, p. 1915-1953, 2009.</p>
<p>DRUCKER, H. <i>et al.</i> Support vector regression machines. In: <b>Advances in Neural Information Processing Systems 9</b>. Cambridge: MIT Press, 1997. p. 155-161.</p>
<p>HOCHREITER, S.; SCHMIDHUBER, J. Long short-term memory. <b>Neural Computation</b>, v. 9, n. 8, p. 1735-1780, 1997.</p>
<p>IQUIAPAZA, R. A.; VAZ, G. F. C.; BORGES, S. L. A avaliação de portfólio de estratégias de investimento de timing de volatilidade e timing de recompensa ao risco: o caso brasileiro. <b>Revista de Finanças Aplicadas</b>, v. 7, n. 2, p. 1-19, 2016.</p>
<p>J.P. MORGAN; REUTERS. <b>RiskMetrics</b>: technical document. 4. ed. New York: J.P. Morgan, 1996.</p>
<p>KIRBY, C.; OSTDIEK, B. It's all in the timing: simple active portfolio strategies that outperform naive diversification. <b>Journal of Financial and Quantitative Analysis</b>, v. 47, n. 2, p. 437-467, 2012.</p>
<p>LEDOIT, O.; WOLF, M. A well-conditioned estimator for large-dimensional covariance matrices. <b>Journal of Multivariate Analysis</b>, v. 88, n. 2, p. 365-411, 2004.</p>
<p>LÓPEZ DE PRADO, M. Building diversified portfolios that outperform out of sample. <b>The Journal of Portfolio Management</b>, v. 42, n. 4, p. 59-69, 2016.</p>
<p>MARKOWITZ, H. Portfolio selection. <b>The Journal of Finance</b>, v. 7, n. 1, p. 77-91, 1952.</p>
<p>MICHAUD, R. O. <b>Efficient asset management</b>: a practical guide to stock portfolio optimization and asset allocation. Boston: Harvard Business School Press, 1998.</p>
<p>NEWEY, W. K.; WEST, K. D. A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. <b>Econometrica</b>, v. 55, n. 3, p. 703-708, 1987.</p>
<p>PATTON, A. J. Volatility forecast comparison using imperfect volatility proxies. <b>Journal of Econometrics</b>, v. 160, n. 1, p. 246-256, 2011.</p>
<p>POLITIS, D. N.; ROMANO, J. P. A circular block-resampling procedure for stationary data. In: LEPAGE, R.; BILLARD, L. (ed.). <b>Exploring the limits of bootstrap</b>. New York: Wiley, 1992. p. 263-270.</p>
</div></body></html>"""


def imprimir(pg: dict) -> int:
    (tmp / "relatorio.html").write_text(montar(pg), encoding="utf-8")
    subprocess.run([navegador, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={tmp / 'perfil'}",
                    f"--print-to-pdf={pdf}", (tmp / "relatorio.html").as_uri()], check=True, capture_output=True, timeout=180)
    return len(PdfReader(pdf).pages)


tmp = RAIZ / "relatorio" / "_tmp"
tmp.mkdir(parents=True, exist_ok=True)
navegador = next((c for c in [shutil.which("msedge"), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                              shutil.which("google-chrome"), shutil.which("chromium")] if c and Path(c).exists()), None)
assert navegador, "Edge/Chrome não encontrado"
pdf = RAIZ / "relatorio" / "CAD226_Backtest_IA_Andre_Villaca.pdf"
from pypdf import PdfReader  # noqa: E402

pg = {}
for _ in range(3):
    total = imprimir(pg)
    textos = [(p.extract_text() or "").splitlines() for p in PdfReader(pdf).pages]
    novo = {}
    for _, t in SUM:
        for k, linhas in enumerate(textos[2:], 3):
            if any(l.strip() == t for l in linhas):
                novo[t] = k
                break
    if novo == pg:
        break
    pg = novo
print(pdf, total, "páginas | sumário:", pg, "| não achados:", [t for _, t in SUM if t not in pg])
