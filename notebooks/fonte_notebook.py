# %% [markdown]
# # CAD226 — Finanças Computacionais e Big Data
# ## Atividade para casa: Backtest avançado e seleção de modelos de IA
# **Aluno:** André Miranda Villaça · **Professor:** Robert Aldo Iquiapaza · UFMG, 2026/2
#
# Este notebook constrói um pipeline de *backtest* fora da amostra para **dez ações de energia elétrica e saneamento da B3**,
# com rebalanceamento **trimestral (63 pregões)**, custos de transação sobre o *turnover*, estimação de risco por
# **GARCH(1,1) e Ledoit-Wolf**, e previsão de retornos por **três modelos de IA (XGBoost, SVR e LSTM)** combinados em um
# *ensemble* ponderado.
#
# | Item do enunciado | Onde está |
# |---|---|
# | 1. Universo e critério de seleção | Seção 1 |
# | 2. Estimação alternativa de risco ($\Sigma_t$) e retorno ($\mu_t$) | Seções 3 e 5 |
# | 3. Comparação e combinação de pelo menos 3 modelos de IA | Seção 4 |
# | 4. Rebalanceamento trimestral e fricções | Seção 6 |
# | 5. Relatório de desempenho e governança | Seções 7 e 8 |
#
# **Como executar:** *Ambiente de execução → Executar tudo*. Os dados usados no relatório estão congelados no repositório
# (pasta `data/`) e são lidos de lá, para que os números sejam reproduzíveis. A execução completa leva alguns minutos,
# principalmente pelo treino da LSTM.

# %% Célula 1: instalação e importação de pacotes
import sys, os, json, time, subprocess, warnings

if "google.colab" in sys.modules:  # no Colab só falta o pacote arch (GARCH)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "arch"], check=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch
import torch.nn as nn
from arch import arch_model
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor
from IPython.display import display

warnings.filterwarnings("ignore")
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False})

SEMENTE = 42
np.random.seed(SEMENTE)
torch.manual_seed(SEMENTE)
torch.set_num_threads(min(4, os.cpu_count() or 1))
print("Ambiente configurado | torch", torch.__version__)

# %% Célula 2: parâmetros do estudo (todos definidos antes de ver o período de teste)
ATIVOS = ["SBSP3", "EQTL3", "AXIA3", "EGIE3", "CPFE3", "TAEE11", "LIGT3", "ISAE4", "CSMG3", "ENGI11"]
N = len(ATIVOS)
H = 63                          # horizonte da previsão = intervalo entre rebalanceamentos (trimestral)
INICIO_VALIDACAO = "2018-01-01"  # 2018-2020: escolha de hiperparâmetros e do estimador de risco
ULTIMO_DIA_TREINO = "2020-12-31"  # a primeira carteira do teste é montada no último pregão de 2020
CUSTO = 0.0015                  # custo proporcional por unidade de turnover (0,15%, o mesmo do laboratório)
CUSTOS_SENSIBILIDADE = [0.0, 0.0010, 0.0015, 0.0030, 0.0050]
PASSO_AMOSTRA = 5               # treino com uma observação por semana: alvos de 63 dias vizinhos são quase iguais
JANELA_LSTM = 12                # a LSTM vê as últimas 12 semanas de variáveis
DELTA_BL = 2.5                  # aversão ao risco do equilíbrio no Black-Litterman (mesmo valor do laboratório)
URL_DADOS = "https://raw.githubusercontent.com/andrevillaca25-code/cad226-backtest/main/data/"
PASTA_RES = "resultados"
os.makedirs(PASTA_RES, exist_ok=True)

# %% [markdown]
# ## 1. Universo de ativos e critério de seleção (item 1)
#
# **Setor escolhido:** utilidades públicas da B3, isto é, **energia elétrica** (geração, transmissão e distribuição) e
# **saneamento**. É um setor totalmente diferente do exemplo da aula (que tinha apenas CMIG4 do setor), com receitas
# reguladas, perfil defensivo e forte sensibilidade aos juros. Por ser um único setor, os ativos são muito correlacionados,
# o que torna a estimação da matriz de covariância especialmente importante, e é o caso mais exigente para a diversificação.
#
# **Critério objetivo:** entre as empresas de energia e saneamento com cotação no yfinance, as **10 de maior volume
# financeiro médio diário entre maio de 2013 e dezembro de 2020**, com histórico completo desde 2013, excluindo a Cemig
# (já usada no laboratório). A liquidez é medida **antes** do período de teste, para que a escolha do universo não use
# informação futura. A tabela abaixo mostra o ranking completo dos candidatos.

# %% Célula 3: leitura dos dados congelados
def ler(nome, **kw):
    """Lê um arquivo da pasta data/ local ou, no Colab, do repositório no GitHub."""
    local = os.path.join("data", nome)
    return pd.read_csv(local if os.path.exists(local) else URL_DADOS + nome, **kw)

precos = ler("precos_ajustados.csv", index_col=0, parse_dates=True)          # yfinance, auto_adjust=True
cdi_dia = ler("cdi.csv", parse_dates=["data"]).set_index("data")["cdi_dia"]  # Banco Central, série SGS 12
nefin = ler("nefin_factors.csv", index_col=0)                                # NEFIN/USP, fatores diários
nefin["Date"] = pd.to_datetime(nefin["Date"])
nefin = nefin.set_index("Date")
liquidez = ler("liquidez_candidatos.csv")

liquidez["situação"] = np.where(liquidez.ticker.isin(ATIVOS), "selecionada",
                       np.where(liquidez.ticker.str.startswith("CMIG"), "excluída (laboratório)",
                       np.where(liquidez.ini > "2013-05-01", "excluída (histórico curto)", "fora do top 10")))
display(liquidez[["ticker", "empresa", "vol_fin_2013_2020_mi", "ini", "situação"]]
        .rename(columns={"vol_fin_2013_2020_mi": "volume médio 2013-2020 (R$ mi/dia)", "ini": "início da série"}))
print(f"Preços: {precos.index.min():%d/%m/%Y} a {precos.index.max():%d/%m/%Y} ({len(precos)} pregões)")
print(f"NEFIN: até {nefin.index.max():%d/%m/%Y} | CDI: até {cdi_dia.index.max():%d/%m/%Y}")

# %% [markdown]
# ### 1.1 Qualidade dos dados
# Dois problemas foram encontrados e tratados de forma explícita:
# 1. **Feriados registrados como pregão.** O Yahoo registra, por exemplo, 07/09/2017 e 25/12/2017, com o preço repetido em
#    todos os ativos. São removidos os dias em que pelo menos 8 dos 10 ativos têm retorno exatamente zero ou em que o
#    Ibovespa não tem cotação.
# 2. **Evento societário não ajustado.** Em 22/12/2025, primeiro pregão "ex" da reorganização da Axia (bonificação em ações
#    preferenciais resgatáveis, Ofício Circular B3 059/2025-VNC), a AXIA3 abriu R$ 12,87 abaixo do fechamento anterior. O
#    Yahoo não ajustou a série: os −22,5% não foram perda do acionista, que recebeu as novas ações. Para esse dia usa-se o
#    retorno da abertura ao fechamento (R$ 49,93 → R$ 48,65).
#
# Movimentos extremos reais **não** foram removidos, como a queda de 26/10/2026 (pregão após a eleição, com *circuit
# breaker*) e a da Light em 20/05/2026 (anúncio de aumento de capital).

# %% Célula 4: limpeza e retornos diários
r_bruto = precos.pct_change().iloc[1:]
zeros = (r_bruto[ATIVOS].abs() < 1e-12).sum(axis=1)
fantasmas = r_bruto.index[(zeros >= 8) | precos["IBOV"].reindex(r_bruto.index).isna()]
precos_ok = precos.drop(fantasmas)
ret = precos_ok.pct_change().iloc[1:]
AJUSTES = {("2025-12-22", "AXIA3"): 48.65 / 49.93 - 1}
for (dia, ativo), valor in AJUSTES.items():
    print(f"{ativo} em {dia}: retorno de {ret.loc[dia, ativo]:+.2%} substituído por {valor:+.2%}")
    ret.loc[dia, ativo] = valor
print("Dias removidos:", ", ".join(d.strftime("%d/%m/%Y") for d in fantasmas))

rf = cdi_dia.reindex(ret.index).ffill()            # taxa livre de risco diária (CDI)
R = ret[ATIVOS].to_numpy()
datas = ret.index
T = len(datas)
assert not np.isnan(R).any() and not rf.isna().any()

indice = (1 + ret[ATIVOS]).cumprod()
fig, ax = plt.subplots(figsize=(11, 4))
(indice / indice.iloc[0]).plot(ax=ax, lw=1, logy=True)
ax.set_title("Retorno total acumulado (escala log), dados limpos")
ax.legend(ncol=5, fontsize=8)
plt.show()
print(f"Retornos limpos: {T} pregões, de {datas[0]:%d/%m/%Y} a {datas[-1]:%d/%m/%Y}")

# %% [markdown]
# ## 2. Desenho temporal: validação, teste e decisões trimestrais
#
# As decisões ocorrem a cada 63 pregões, sempre no fechamento. A primeira carteira do teste é montada no último pregão de
# 2020 e passa a valer no primeiro pregão de 2021. As datas de decisão anteriores, de 2018 a 2020, formam a **validação**,
# usada apenas para escolher hiperparâmetros e o estimador de risco. Nada do período de teste é usado nessas escolhas.
#
# Em cada decisão, os modelos são re-treinados apenas com observações cujo alvo (o retorno dos 63 pregões seguintes) já
# era conhecido na data. Isso exige um **expurgo (*purge*) de 63 pregões** entre o fim do treino e a decisão. Sem ele, o
# treino usaria retornos que ainda não aconteceram.

# %% Célula 5: datas de decisão
i0 = int(np.searchsorted(datas, pd.Timestamp(ULTIMO_DIA_TREINO), side="right") - 1)
i_val = int(np.searchsorted(datas, pd.Timestamp(INICIO_VALIDACAO)))
DEC_VAL = sorted(i0 - H * k for k in range(1, 100) if i0 - H * k >= i_val)
DEC_TESTE = [i0 + H * k for k in range(100) if i0 + H * k <= T - 2]
DECISOES = DEC_VAL + DEC_TESTE
print(f"Validação: {len(DEC_VAL)} decisões, de {datas[DEC_VAL[0]]:%d/%m/%Y} a {datas[DEC_VAL[-1]]:%d/%m/%Y}")
print(f"Teste: {len(DEC_TESTE)} decisões, de {datas[DEC_TESTE[0]]:%d/%m/%Y} a {datas[DEC_TESTE[-1]]:%d/%m/%Y}; "
      f"retornos fora da amostra de {datas[i0 + 1]:%d/%m/%Y} a {datas[-1]:%d/%m/%Y}")

# %% [markdown]
# ## 3. Estimação alternativa de risco, $\Sigma_t$ (item 2)
#
# No laboratório, $\Sigma$ combinava a volatilidade prevista pelo modelo de ML com a correlação amostral de 252 dias. Aqui
# são comparados quatro estimadores, todos calculados só com dados até a data da decisão:
#
# | Estimador | Variâncias | Correlações |
# |---|---|---|
# | Amostral 252d (referência da aula) | amostrais, 252 dias | amostrais, 252 dias |
# | Ledoit-Wolf | encolhimento de Ledoit e Wolf (2004) sobre 252 dias | idem |
# | EWMA | RiskMetrics, $\lambda = 0{,}94$ | RiskMetrics, $\lambda = 0{,}94$ |
# | GARCH + Ledoit-Wolf | GARCH(1,1) com erros *t* de Student, previsão acumulada para 63 dias | Ledoit-Wolf, 252 dias |
#
# O GARCH (Bollerslev, 1986) prevê a variância dos **próximos 63 dias** levando em conta o agrupamento de volatilidade e a
# reversão à média, o que as janelas móveis não fazem. O encolhimento de Ledoit-Wolf puxa a matriz amostral em direção a
# uma estrutura comum, reduzindo o erro de estimação. O estimador da aula entra apenas como referência: o usado nas
# carteiras é escolhido **entre as três alternativas, na validação**, pelo critério econômico da menor volatilidade
# realizada da carteira de mínima variância nos 63 dias seguintes a cada decisão. A precisão das volatilidades previstas
# é medida pela perda QLIKE (Patton, 2011), robusta a erros na medida da variância realizada.

# %% Célula 6: estimadores de risco
JANELA_COV = 252
JANELA_GARCH = 1000

def cov_amostral(i):
    return np.cov(R[i - JANELA_COV + 1:i + 1].T) * 252

def cov_ledoit_wolf(i):
    return LedoitWolf().fit(R[i - JANELA_COV + 1:i + 1]).covariance_ * 252

def cov_ewma(i, lam=0.94):
    x = R[i - JANELA_COV + 1:i + 1]
    pesos = (1 - lam) * lam ** np.arange(len(x))[::-1]
    pesos /= pesos.sum()
    return (x * pesos[:, None]).T @ x * 252

def var_garch(i, j):
    """Variância anualizada prevista para os próximos H dias, ativo j, GARCH(1,1)-t; None se não convergir."""
    x = R[max(0, i - JANELA_GARCH + 1):i + 1, j] * 100
    try:
        res = arch_model(x, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False)
        if res.params["alpha[1]"] + res.params["beta[1]"] >= 0.999:
            return None
        v = res.forecast(horizon=H, reindex=False).variance.to_numpy()[-1].sum() / 1e4
        return v * 252 / H
    except Exception:
        return None

def cov_garch_lw(i):
    s_lw = cov_ledoit_wolf(i)
    dp = np.sqrt(np.diag(s_lw))
    corr = s_lw / np.outer(dp, dp)
    s_ewma = cov_ewma(i)
    var = np.array([var_garch(i, j) or s_ewma[j, j] for j in range(N)])  # se o GARCH falhar, usa a EWMA
    d = np.sqrt(var)
    return corr * np.outer(d, d), var

ESTIMADORES = ["Amostral 252d (aula)", "Ledoit-Wolf", "EWMA", "GARCH + Ledoit-Wolf"]
t0 = time.time()
COV, VAR_GARCH = {}, {}
for i in DECISOES:
    sg, vg = cov_garch_lw(i)
    COV[i] = {"Amostral 252d (aula)": cov_amostral(i), "Ledoit-Wolf": cov_ledoit_wolf(i), "EWMA": cov_ewma(i), "GARCH + Ledoit-Wolf": sg}
    VAR_GARCH[i] = vg
print(f"Matrizes de covariância estimadas em {len(DECISOES)} datas ({time.time() - t0:.0f} s)")

# %% Célula 7: avaliação dos estimadores de risco (previsão de volatilidade e carteira de mínima variância)
def minima_variancia(S):
    res = minimize(lambda w: w @ S @ w, np.ones(N) / N, jac=lambda w: 2 * S @ w, method="SLSQP", bounds=[(0, 1)] * N,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(N)}],
                   options={"maxiter": 1000, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()

def vol_realizada(i, w):
    """Volatilidade anualizada realizada de pesos fixos nos H pregões seguintes à decisão i."""
    return (R[i + 1:i + H + 1] @ w).std() * np.sqrt(252)

linhas = []
for i in DECISOES:
    if i + H >= T:
        continue
    var_real = (R[i + 1:i + H + 1] ** 2).sum(axis=0) * 252 / H   # variância realizada anualizada de cada ativo
    for nome in ESTIMADORES:
        S = COV[i][nome]
        prev = np.diag(S)
        qlike = var_real / prev - np.log(var_real / prev) - 1        # perda QLIKE (Patton, 2011)
        linhas.append({"decisao": i, "bloco": "validação" if i < i0 else "teste", "estimador": nome,
                       "QLIKE": qlike.mean(), "RMSE vol (p.p.)": np.sqrt(((np.sqrt(prev) - np.sqrt(var_real)) ** 2).mean()) * 100,
                       "vol. realizada mín. var. (%)": vol_realizada(i, minima_variancia(S)) * 100})
aval_risco = pd.DataFrame(linhas)
tab_risco = aval_risco.groupby(["bloco", "estimador"])[["QLIKE", "RMSE vol (p.p.)", "vol. realizada mín. var. (%)"]].mean().round(3)
display(tab_risco)
ALTERNATIVOS = [e for e in ESTIMADORES if e != "Amostral 252d (aula)"]   # o da aula entra só como referência
ESTIMADOR = tab_risco.loc["validação", "vol. realizada mín. var. (%)"].loc[ALTERNATIVOS].idxmin()
print(f"Estimador escolhido na validação, entre as alternativas: {ESTIMADOR}")
SIGMA = {i: COV[i][ESTIMADOR] for i in DECISOES}

# %% [markdown]
# ## 4. Previsão de retornos com IA: três modelos e *ensemble* (item 3)
#
# **Alvo.** Retorno simples **acumulado nos 63 pregões seguintes, em excesso ao CDI** do mesmo período. O horizonte é igual
# ao intervalo entre rebalanceamentos: no laboratório, o modelo previa o retorno de um dia, mas a carteira ficava parada
# por seis meses.
#
# **Variáveis (17), todas conhecidas no fechamento da data:** retornos de 5, 21, 63, 126 e 252 pregões; volatilidades de
# 21 e 63 pregões e sua razão; distância à média de 200 pregões; queda desde o máximo de 252 pregões; beta de 252 pregões;
# momento relativo ao setor; retornos de 21 e 63 pregões e volatilidade do Ibovespa; nível do CDI e sua variação em 63
# pregões. Os juros entram porque empresas de utilidade pública se comportam, em parte, como títulos de renda fixa.
#
# **Modelos.** Um único modelo para os dez ativos (painel), re-treinado em cada decisão:
# - **XGBoost** (Chen e Guestrin, 2016): árvores de *gradient boosting*, capturam não linearidades e interações;
# - **SVR** com kernel RBF: regressão de vetores de suporte, com padronização ajustada só no treino;
# - **LSTM** (Hochreiter e Schmidhuber, 1997): rede recorrente que lê a sequência das últimas 12 semanas de variáveis.
#   Média de três sementes, para reduzir a variância do treino.
#
# **Referência ingênua:** a média histórica do excesso de retorno de 63 dias de cada ativo no treino. O $R^2$ fora da
# amostra compara cada modelo a ela (Campbell e Thompson, 2008): positivo significa que o modelo erra menos que a média.
#
# **Seleção e combinação.** Uma pequena grade de hiperparâmetros de cada modelo é avaliada **só na validação**, pelo RMSE.
# Depois, o *ensemble* pondera os três modelos pelo inverso do erro quadrático médio das previsões **já realizadas** até
# cada data. O peso de cada modelo muda ao longo do teste conforme o seu histórico, sem nunca olhar para o futuro.

# %% Célula 8: engenharia de variáveis e alvo
def variaveis_e_alvo(ret, rf):
    """Variáveis conhecidas no fechamento de cada pregão (só janelas para trás) e alvo dos H pregões seguintes."""
    lr = np.log1p(ret[ATIVOS])
    lr_ib = np.log1p(ret["IBOV"])
    idx = (1 + ret[ATIVOS]).cumprod()
    cdi_aa = (1 + rf) ** 252 - 1
    V = {}
    for n_ in (5, 21, 63, 126, 252):
        V[f"ret_{n_}"] = lr.rolling(n_).sum()
    V["vol_21"] = lr.rolling(21).std() * np.sqrt(252)
    V["vol_63"] = lr.rolling(63).std() * np.sqrt(252)
    V["vol_razao"] = V["vol_21"] / V["vol_63"]
    V["dist_mm200"] = idx / idx.rolling(200).mean() - 1
    V["queda_max252"] = idx / idx.rolling(252).max() - 1
    V["beta_252"] = pd.DataFrame({a: lr[a].rolling(252).cov(lr_ib) for a in ATIVOS}).div(lr_ib.rolling(252).var(), axis=0)
    V["mom_relativo_63"] = V["ret_63"].sub(V["ret_63"].mean(axis=1), axis=0)
    mercado = {"ibov_ret_21": lr_ib.rolling(21).sum(), "ibov_ret_63": lr_ib.rolling(63).sum(),
               "ibov_vol_21": lr_ib.rolling(21).std() * np.sqrt(252), "cdi_aa": cdi_aa, "cdi_var_63": cdi_aa - cdi_aa.shift(63)}
    for k, s in mercado.items():
        V[k] = pd.DataFrame({a: s for a in ATIVOS})
    X3 = np.stack([V[k][ATIVOS].to_numpy() for k in V], axis=-1)       # (pregões, ativos, variáveis)
    fator_cdi = (1 + rf).cumprod()
    alvo = (idx.shift(-H) / idx - 1).sub(fator_cdi.shift(-H) / fator_cdi - 1, axis=0)   # excesso de retorno em 63 dias
    return X3, alvo[ATIVOS].to_numpy(), list(V)

X3, Y, VARIAVEIS = variaveis_e_alvo(ret, rf)
inicio_valido = int(np.argmax(~np.isnan(X3).any(axis=(1, 2))))
print(f"{len(VARIAVEIS)} variáveis: {', '.join(VARIAVEIS)}")
print(f"Primeiro pregão com todas as variáveis: {datas[inicio_valido]:%d/%m/%Y}")

# %% Célula 9: conjuntos de treino com expurgo e os três modelos
def linhas_treino(i):
    """Datas de treino para a decisão i: só alvos já realizados (d + H <= i), uma por semana, com janela da LSTM completa."""
    ultimo = i - H
    primeiro = inicio_valido + PASSO_AMOSTRA * (JANELA_LSTM - 1)
    return np.arange(ultimo, primeiro - 1, -PASSO_AMOSTRA)[::-1]

def montar(dias):
    """Empilha (dia, ativo): matriz de variáveis, sequências para a LSTM, alvo e código do ativo."""
    X = X3[dias].reshape(-1, len(VARIAVEIS))
    seq_idx = dias[:, None] - PASSO_AMOSTRA * np.arange(JANELA_LSTM)[::-1][None, :]        # (dias, passos)
    S = X3[seq_idx].transpose(0, 2, 1, 3).reshape(-1, JANELA_LSTM, len(VARIAVEIS))          # (dias*ativos, passos, variáveis)
    y = Y[dias].reshape(-1)
    ativo = np.tile(np.arange(N), len(dias))
    return X, S, y, ativo

class RedeLSTM(nn.Module):
    def __init__(self, n_var, n_ocultas):
        super().__init__()
        self.lstm = nn.LSTM(n_var, n_ocultas, batch_first=True)
        self.saida = nn.Linear(n_ocultas, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.saida(h[:, -1]).squeeze(-1)

def prever_lstm(S_tr, y_tr, S_te, ocultas, epocas=30, sementes=(0, 1, 2)):
    mu, dp = S_tr[:, -1].mean(0), S_tr[:, -1].std(0) + 1e-8      # padronização estimada só no treino
    xt = torch.tensor((S_tr - mu) / dp, dtype=torch.float32)
    xp = torch.tensor((S_te - mu) / dp, dtype=torch.float32)
    ym, ys = y_tr.mean(), y_tr.std()
    yt = torch.tensor((y_tr - ym) / ys, dtype=torch.float32)
    saidas = []
    for s in sementes:
        torch.manual_seed(SEMENTE + s)
        g = torch.Generator().manual_seed(SEMENTE + s)
        rede = RedeLSTM(xt.shape[-1], ocultas)
        opt = torch.optim.Adam(rede.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(epocas):
            ordem = torch.randperm(len(xt), generator=g)
            for b in range(0, len(xt), 256):
                k = ordem[b:b + 256]
                opt.zero_grad()
                perda = ((rede(xt[k]) - yt[k]) ** 2).mean()
                perda.backward()
                opt.step()
        rede.eval()
        with torch.no_grad():
            saidas.append(rede(xp).numpy() * ys + ym)
    return np.mean(saidas, axis=0)

def prever(modelo, cfg, tr, te):
    X_tr, S_tr, y_tr, _ = tr
    X_te, S_te, _, _ = te
    if modelo == "XGBoost":
        m = XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=cfg, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=10, random_state=SEMENTE, n_jobs=4)
        return m.fit(X_tr, y_tr).predict(X_te)
    if modelo == "SVR":
        m = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=cfg, epsilon=0.01, gamma="scale"))
        return m.fit(X_tr, y_tr).predict(X_te)
    if modelo == "LSTM":
        return prever_lstm(S_tr, y_tr, S_te, ocultas=cfg)
    raise ValueError(modelo)

MODELOS = ["XGBoost", "SVR", "LSTM"]
GRADE = {"XGBoost": [2, 4], "SVR": [0.1, 1.0], "LSTM": [8, 32]}   # profundidade, C, unidades ocultas
NOME_CFG = {"XGBoost": "profundidade máxima", "SVR": "C", "LSTM": "unidades ocultas"}

# %% Célula 9a: teste de vazamento de informação
# Os retornos e o CDI posteriores a uma data de decisão são trocados por valores aleatórios. Se alguma informação do futuro
# entrasse na decisão, as variáveis da data ou os alvos usados no treino mudariam.
i_t = DEC_TESTE[len(DEC_TESTE) // 2]
gen_t = np.random.default_rng(0)
ret_falso, rf_falso = ret.copy(), rf.copy()
ret_falso.iloc[i_t + 1:] = gen_t.normal(0, 0.05, ret_falso.iloc[i_t + 1:].shape)
rf_falso.iloc[i_t + 1:] = 0.002
X3_f, Y_f, _ = variaveis_e_alvo(ret_falso, rf_falso)
dias_t = linhas_treino(i_t)
assert np.allclose(X3_f[:i_t + 1], X3[:i_t + 1], equal_nan=True), "variáveis usam dados futuros"
assert np.allclose(Y_f[dias_t], Y[dias_t]), "alvos do treino usam dados posteriores à decisão"
assert not np.allclose(Y_f[i_t], Y[i_t]), "o teste não é sensível"   # o alvo da própria decisão muda, como deve
print(f"Teste de vazamento aprovado na decisão de {datas[i_t]:%d/%m/%Y}: variáveis e {len(dias_t)} datas de treino "
      "não mudam quando o futuro é trocado por ruído.")

# %% Célula 10: previsões walk-forward (validação com a grade; teste só com a configuração escolhida)
t0 = time.time()
registros = []
cache_dados = {}
def dados_decisao(i):
    if i not in cache_dados:
        tr = montar(linhas_treino(i))
        te = montar(np.array([i]))
        ingenua = pd.Series(tr[2]).groupby(tr[3]).mean().reindex(range(N)).to_numpy()
        cache_dados[i] = (tr, te, ingenua)
    return cache_dados[i]

def registrar(i, modelo, cfg, pred, ingenua, n_treino):
    for j in range(N):
        registros.append({"decisao": i, "data": datas[i], "bloco": "validação" if i < i0 else "teste", "ativo": ATIVOS[j],
                          "modelo": modelo, "cfg": cfg, "previsto": pred[j], "ingenua": ingenua[j], "realizado": Y[i, j],
                          "n_treino": n_treino})

for i in DEC_VAL:
    tr, te, ingenua = dados_decisao(i)
    for modelo in MODELOS:
        for cfg in GRADE[modelo]:
            registrar(i, modelo, cfg, prever(modelo, cfg, tr, te), ingenua, len(tr[2]))
prev_val = pd.DataFrame(registros)
rmse_val = prev_val.assign(e2=(prev_val.previsto - prev_val.realizado) ** 2).groupby(["modelo", "cfg"]).e2.mean() ** 0.5
display((rmse_val * 100).round(3).rename("RMSE na validação (p.p.)").to_frame())
CFG = {m: min(GRADE[m], key=lambda c: rmse_val.loc[(m, c)]) for m in MODELOS}
print("Configurações escolhidas na validação:", {m: f"{NOME_CFG[m]} = {c}" for m, c in CFG.items()},
      f"({time.time() - t0:.0f} s)")

registros = [x for x in registros if x["cfg"] == CFG[x["modelo"]]]
for i in DEC_TESTE:
    tr, te, ingenua = dados_decisao(i)
    for modelo in MODELOS:
        registrar(i, modelo, CFG[modelo], prever(modelo, CFG[modelo], tr, te), ingenua, len(tr[2]))
prev = pd.DataFrame(registros).drop(columns="cfg")
print(f"Previsões concluídas: {len(prev)} ({time.time() - t0:.0f} s no total)")

# %% Célula 11: ensemble ponderado pelo erro passado e encolhimento das visões
largo = prev.pivot_table(index=["decisao", "ativo"], columns="modelo", values="previsto")
base_prev = prev.drop_duplicates(["decisao", "ativo"]).set_index(["decisao", "ativo"])[["data", "bloco", "ingenua", "realizado"]]
largo = base_prev.join(largo).reset_index()

pesos_ens, lambdas = {}, {}
largo["Ensemble"] = np.nan
for i in DECISOES:
    passado = largo[(largo.decisao + H <= i) & largo.realizado.notna()]     # previsões cujo alvo já era conhecido em i
    if len(passado):
        mse = {m: ((passado[m] - passado.realizado) ** 2).mean() for m in MODELOS}
        inv = {m: 1 / v for m, v in mse.items()}
        pesos_ens[i] = {m: inv[m] / sum(inv.values()) for m in MODELOS}
    else:
        pesos_ens[i] = {m: 1 / len(MODELOS) for m in MODELOS}
    agora = largo.decisao == i
    largo.loc[agora, "Ensemble"] = sum(pesos_ens[i][m] * largo.loc[agora, m] for m in MODELOS)
    # confiança nas visões = R² fora da amostra do ensemble até a data (zero se não supera a média histórica)
    passado = largo[(largo.decisao + H <= i) & largo.realizado.notna() & largo.Ensemble.notna()]
    if len(passado):
        r2 = 1 - ((passado.Ensemble - passado.realizado) ** 2).sum() / ((passado.ingenua - passado.realizado) ** 2).sum()
    else:
        r2 = 0.0
    lambdas[i] = float(np.clip(r2, 0, 1))

def precisao(df, col):
    d = df[df.realizado.notna()]
    e = d[col] - d.realizado
    ic = d.groupby("decisao").apply(lambda g: spearmanr(g[col], g.realizado)[0] if g[col].std() > 0 else np.nan)
    return {"RMSE (p.p.)": np.sqrt((e ** 2).mean()) * 100, "MAE (p.p.)": e.abs().mean() * 100,
            "R² fora da amostra (%)": (1 - (e ** 2).sum() / ((d.ingenua - d.realizado) ** 2).sum()) * 100,
            "acerto do sinal (%)": ((d[col] > 0) == (d.realizado > 0)).mean() * 100,
            "IC médio (Spearman)": ic.mean(), "n": len(d)}

tab_prev = pd.DataFrame({(b, m): precisao(largo[largo.bloco == b], m)
                         for b in ("validação", "teste") for m in MODELOS + ["Ensemble", "ingenua"]}).T
tab_prev.index = tab_prev.index.set_levels(tab_prev.index.levels[1].str.replace("ingenua", "Média histórica"), level=1)
display(tab_prev.round(3))
peso_df = pd.DataFrame(pesos_ens).T.set_axis([datas[i] for i in pesos_ens])
print("Pesos do ensemble na primeira e na última decisão do teste:")
display(peso_df.loc[[datas[DEC_TESTE[0]], datas[DEC_TESTE[-1]]]].round(3))
print("Confiança nas visões (λ) ao longo do teste:", [round(lambdas[i], 3) for i in DEC_TESTE])

# %% [markdown]
# ## 5. Retorno esperado: encolhimento bayesiano das previsões (item 2)
#
# O retorno esperado anualizado que alimenta as carteiras combina o **equilíbrio** e as **visões da IA** no espírito de
# Black e Litterman (1992):
#
# $$\mu_t = (1 - \lambda_t)\,\pi_t + \lambda_t\,Q_t, \qquad \pi_t = \delta\,\Sigma_t\,w_{eq}, \qquad Q_t = 4 \times \text{previsão do ensemble para 63 dias}$$
#
# Essa é exatamente a média *a posteriori* do Black-Litterman com $P = I$ e incerteza das visões
# $\Omega = \frac{1 - \lambda_t}{\lambda_t}\,\tau\Sigma_t$. A diferença em relação à aula está na calibração da confiança:
# em vez de fixar $\Omega$ de forma arbitrária, $\lambda_t$ é o **$R^2$ fora da amostra do ensemble até a data**, limitado
# a $[0, 1]$. Se a IA não errou menos que a média histórica, $\lambda_t = 0$ e a carteira volta ao equilíbrio. Como não há
# dados de capitalização de mercado, o equilíbrio usa pesos iguais ($w_{eq} = 1/N$), como no laboratório.

# %% Célula 12: estratégias de alocação
def tangente(mu, S):
    """Máximo índice de Sharpe sem venda a descoberto (min y'Sy com mu'y = 1, y >= 0). None se nenhum mu > 0."""
    if mu.max() <= 0:
        return None
    y0 = np.zeros(N)
    y0[np.argmax(mu)] = 1 / mu.max()
    res = minimize(lambda y: y @ S @ y, y0, jac=lambda y: 2 * S @ y, method="SLSQP", bounds=[(0, None)] * N,
                   constraints=[{"type": "eq", "fun": lambda y: mu @ y - 1, "jac": lambda y: mu}],
                   options={"maxiter": 1000, "ftol": 1e-14})
    y = np.clip(res.x, 0, None)
    return y / y.sum()

def var_ivp(S, idx):
    s = S[np.ix_(idx, idx)]
    w = 1 / np.diag(s)
    w /= w.sum()
    return w @ s @ w

def hrp(S):
    """Hierarchical Risk Parity (López de Prado, 2016): agrupamento, quase-diagonalização e bisseção recursiva."""
    dp = np.sqrt(np.diag(S))
    dist = np.sqrt(np.clip(0.5 * (1 - S / np.outer(dp, dp)), 0, None))
    np.fill_diagonal(dist, 0)
    ordem = list(leaves_list(linkage(squareform(dist, checks=False), method="single")))
    w, grupos = np.ones(N), [ordem]
    while grupos:
        novos = []
        for g in grupos:
            if len(g) < 2:
                continue
            a, b = g[:len(g) // 2], g[len(g) // 2:]
            va, vb = var_ivp(S, a), var_ivp(S, b)
            w[a] *= 1 - va / (va + vb)
            w[b] *= va / (va + vb)
            novos += [a, b]
        grupos = novos
    return w / w.sum()

ESTRATEGIAS = ["1/N", "Mínima variância", "Volatility Timing", "HRP", "Reward-to-Risk (IA)", "Tangente (IA)", "Tangente BL (IA encolhida)"]
alvos = {e: {} for e in ESTRATEGIAS}
recursos = []                               # registra quando uma regra de contingência foi acionada
mu_hist = {}
for i in DEC_TESTE:
    S = SIGMA[i]
    var = np.diag(S)
    q = 4 * largo[largo.decisao == i].set_index("ativo").loc[ATIVOS, "Ensemble"].to_numpy()    # visões anualizadas
    pi = DELTA_BL * S @ (np.ones(N) / N)
    mu = (1 - lambdas[i]) * pi + lambdas[i] * q
    mu_hist[i] = {"pi": pi, "Q": q, "mu": mu}
    alvos["1/N"][i] = np.ones(N) / N
    alvos["Mínima variância"][i] = minima_variancia(S)
    alvos["Volatility Timing"][i] = (1 / var) / (1 / var).sum()                 # Kirby e Ostdiek (2012), eta = 1
    alvos["HRP"][i] = hrp(S)
    sinal = np.maximum(q, 0) / var                                                # Reward-to-Risk Timing, eta = 1
    if sinal.sum() > 0:
        alvos["Reward-to-Risk (IA)"][i] = sinal / sinal.sum()
    else:
        alvos["Reward-to-Risk (IA)"][i] = np.ones(N) / N
        recursos.append((datas[i], "Reward-to-Risk (IA)", "todas as visões negativas: 1/N"))
    w = tangente(q, S)
    if w is None:
        w = alvos["Mínima variância"][i]
        recursos.append((datas[i], "Tangente (IA)", "todas as visões negativas: mínima variância"))
    alvos["Tangente (IA)"][i] = w
    w = tangente(mu, S)
    if w is None:
        w = alvos["Mínima variância"][i]
        recursos.append((datas[i], "Tangente BL (IA encolhida)", "nenhum retorno esperado positivo: mínima variância"))
    alvos["Tangente BL (IA encolhida)"][i] = w
print("Regras de contingência acionadas:", recursos if recursos else "nenhuma")

# %% [markdown]
# ## 6. Backtest trimestral com custos de transação (item 4)
#
# Regras da simulação:
# - a decisão usa dados até o fechamento do pregão $t$ e a nova carteira vale a partir de $t+1$;
# - a carteira inicial é comprada a partir do caixa (*turnover* de 100% em todas as estratégias);
# - entre rebalanceamentos, os pesos **flutuam com os preços** (no laboratório os pesos ficavam constantes, o que equivale
#   a rebalancear todo dia sem custo);
# - no rebalanceamento, $TO_t = \sum_i |w_{i,t}^{alvo} - w_{i,t}^{atual}|$ e o retorno do dia é reduzido pelo fator
#   $(1 - c \cdot TO_t)$, com $c = 0{,}15\%$;
# - sem alavancagem nem venda a descoberto. O *Volatility Scaling* do laboratório não foi reproduzido porque alavancava
#   a carteira até 2 vezes sem custo de financiamento.

# %% Célula 13: motor do backtest
def simular(pesos_alvo, custo=CUSTO):
    w = np.zeros(N)
    saida, giros = np.full(T, np.nan), {}
    for j in range(i0 + 1, T):
        fator = 1.0
        if j - 1 in pesos_alvo:
            novo = pesos_alvo[j - 1]
            giros[j - 1] = np.abs(novo - w).sum()
            fator = 1 - custo * giros[j - 1]
            w = novo.copy()
        rp = w @ R[j]
        saida[j] = fator * (1 + rp) - 1
        w = w * (1 + R[j]) / (1 + rp)
    return pd.Series(saida, index=datas).iloc[i0 + 1:], giros

carteiras, giros = {}, {}
for e in ESTRATEGIAS:
    carteiras[e], giros[e] = simular(alvos[e])
ret_teste = pd.DataFrame(carteiras)
ret_teste["Ibovespa"] = ret["IBOV"].iloc[i0 + 1:]
rf_teste = rf.iloc[i0 + 1:]
anos = len(ret_teste) / 252

fig, ax = plt.subplots(figsize=(11, 4.5))
(1 + ret_teste).cumprod().plot(ax=ax, lw=1.2)
ax.set_title("Backtest fora da amostra, rebalanceamento trimestral, líquido de custos (R$ 1 investido)")
ax.legend(ncol=4, fontsize=8)
plt.show()

# %% [markdown]
# ## 7. Painel de desempenho (item 5)
#
# Métricas no período de teste: retorno anualizado (geométrico), volatilidade anualizada, índice de Sharpe sobre o CDI,
# queda máxima (*maximum drawdown*), CVaR diário de 95%, *turnover* anualizado (sem a compra inicial) e alfas anualizados
# do CAPM (contra o Ibovespa) e do modelo de cinco fatores do NEFIN (mercado, tamanho, valor, momento e iliquidez). Os
# erros-padrão das regressões são de Newey-West (10 defasagens), que corrigem autocorrelação e heterocedasticidade. Os
# fatores do NEFIN vão até 08/09/2026, então o alfa NEFIN cobre o teste até essa data.
#
# A última coluna testa se o Sharpe de cada estratégia difere do 1/N: intervalo de 95% por *bootstrap* em blocos
# circulares de 21 pregões, que preserva a dependência entre dias vizinhos.

# %% Célula 14: métricas, alfas e teste do Sharpe
def sharpe(x, r_f):
    e = x - r_f
    return e.mean() / e.std() * np.sqrt(252)

def alfa(y, X):
    m = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    return m.params["const"] * 252, m.pvalues["const"]

def ic_sharpe(a, b, r_f, reps=2000, bloco=21):
    """IC de 95% da diferença de Sharpe (a - b) por bootstrap em blocos circulares."""
    gen = np.random.default_rng(SEMENTE)
    ea, eb = (a - r_f).to_numpy(), (b - r_f).to_numpy()
    n = len(ea)
    difs = []
    for _ in range(reps):
        inicios = gen.integers(0, n, int(np.ceil(n / bloco)))
        k = (inicios[:, None] + np.arange(bloco)[None, :]).ravel()[:n] % n
        difs.append((ea[k].mean() / ea[k].std() - eb[k].mean() / eb[k].std()) * np.sqrt(252))
    return np.percentile(difs, [2.5, 97.5])

fat = nefin.reindex(ret_teste.index).dropna()
linhas = []
for e in ret_teste.columns:
    s = ret_teste[e]
    cum = (1 + s).cumprod()
    q05 = s.quantile(0.05)
    a_capm, p_capm = alfa(s - rf_teste, ret_teste["Ibovespa"] - rf_teste)
    a_nef, p_nef = alfa((s - rf_teste).loc[fat.index], fat[["Rm_minus_Rf", "SMB", "HML", "WML", "IML"]])
    g = giros.get(e, {})
    ic = ic_sharpe(s, ret_teste["1/N"], rf_teste) if e not in ("1/N", "Ibovespa") else (np.nan, np.nan)
    w_med = np.mean([alvos[e][i] for i in DEC_TESTE], axis=0) if e in alvos else None
    linhas.append({"Estratégia": e,
                   "Retorno a.a. (%)": (cum.iloc[-1] ** (1 / anos) - 1) * 100,
                   "Volatilidade a.a. (%)": s.std() * np.sqrt(252) * 100,
                   "Sharpe": sharpe(s, rf_teste),
                   "Max drawdown (%)": (cum / cum.cummax() - 1).min() * 100,
                   "CVaR 95% diário (%)": s[s <= q05].mean() * 100,
                   "Turnover a.a. (%)": sum(list(g.values())[1:]) / anos * 100 if g else np.nan,
                   "Alfa CAPM a.a. (%)": a_capm * 100, "p CAPM": p_capm,
                   "Alfa NEFIN a.a. (%)": a_nef * 100, "p NEFIN": p_nef,
                   "ΔSharpe vs 1/N, IC 2,5%": ic[0], "ΔSharpe vs 1/N, IC 97,5%": ic[1],
                   "N efetivo médio": np.mean([1 / (alvos[e][i] ** 2).sum() for i in DEC_TESTE]) if e in alvos else np.nan,
                   "Peso máximo médio (%)": np.mean([alvos[e][i].max() for i in DEC_TESTE]) * 100 if e in alvos else np.nan})
painel = pd.DataFrame(linhas).set_index("Estratégia")
painel.loc["Ibovespa", ["Alfa CAPM a.a. (%)", "p CAPM"]] = np.nan   # zero por construção: o p-valor seria só ruído numérico
print(f"Teste: {ret_teste.index[0]:%d/%m/%Y} a {ret_teste.index[-1]:%d/%m/%Y} ({len(ret_teste)} pregões, {len(DEC_TESTE)} rebalanceamentos); "
      f"CDI médio {((1 + rf_teste).prod() ** (1 / anos) - 1) * 100:.2f}% a.a.")
display(painel.round(3))

# %% Célula 15: sensibilidade aos custos e efeito do estimador de risco
sens = {}
for c in CUSTOS_SENSIBILIDADE:
    sens[f"{c * 100:.2f}%"] = {e: sharpe(simular(alvos[e], c)[0], rf_teste) for e in ESTRATEGIAS}
tab_custos = pd.DataFrame(sens)
tab_custos.columns.name = "custo por unidade de turnover"
print("Índice de Sharpe conforme o custo de transação")
display(tab_custos.round(3))

linhas = []
for nome in ESTIMADORES:
    for estr, regra in (("Mínima variância", minima_variancia), ("Volatility Timing", lambda S: (1 / np.diag(S)) / (1 / np.diag(S)).sum())):
        s, g = simular({i: regra(COV[i][nome]) for i in DEC_TESTE})
        linhas.append({"estimador": nome, "estratégia": estr, "Volatilidade a.a. (%)": s.std() * np.sqrt(252) * 100,
                       "Sharpe": sharpe(s, rf_teste), "Turnover a.a. (%)": sum(list(g.values())[1:]) / anos * 100})
tab_ablacao = pd.DataFrame(linhas).set_index(["estratégia", "estimador"]).sort_index()
print("Efeito do estimador de risco no teste (mesmas regras de carteira)")
display(tab_ablacao.round(2))

# %% Célula 16: pesos ao longo do tempo
fig, eixos = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, e in zip(eixos, ["Mínima variância", "Tangente (IA)", "Tangente BL (IA encolhida)"]):
    w = pd.DataFrame([alvos[e][i] for i in DEC_TESTE], index=[datas[i].strftime("%Y-%m") for i in DEC_TESTE], columns=ATIVOS)
    w.plot(kind="bar", stacked=True, ax=ax, width=.85, legend=False, colormap="tab10")
    ax.set_title(e, fontsize=10)
    ax.tick_params(axis="x", labelsize=6)
eixos[-1].legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.show()

print("Retorno por ano civil (%), líquido de custos")
display(((1 + ret_teste).groupby(ret_teste.index.year).prod() - 1).mul(100).round(1))
tg = pd.DataFrame([alvos["Tangente (IA)"][i] for i in DEC_TESTE], index=[datas[i] for i in DEC_TESTE], columns=ATIVOS)
print("Tangente (IA): maior posição em cada rebalanceamento")
display(pd.DataFrame({"ativo": tg.idxmax(axis=1), "peso (%)": (tg.max(axis=1) * 100).round(0), "ativos com peso > 5%": (tg > .05).sum(axis=1)}))

# %% Célula 16a: leitura crítica dos resultados, calculada a partir das tabelas acima
dif = painel.dropna(subset=["ΔSharpe vs 1/N, IC 2,5%"])
signif = dif[(dif["ΔSharpe vs 1/N, IC 2,5%"] > 0) | (dif["ΔSharpe vs 1/N, IC 97,5%"] < 0)].index.tolist()
alfas = painel[(painel["p CAPM"] < 0.05) | (painel["p NEFIN"] < 0.05)].drop(index="Ibovespa", errors="ignore").index.tolist()
melhor = tab_prev.loc["teste", "R² fora da amostra (%)"].drop("Média histórica").idxmax()
print(f"1. Sharpe diferente do 1/N com 95% de confiança: {signif if signif else 'nenhuma estratégia'}.")
print(f"2. Alfa significativo a 5% (CAPM ou NEFIN): {alfas if alfas else 'nenhuma estratégia'}.")
print(f"3. Melhor modelo no teste pelo R² fora da amostra: {melhor} "
      f"({tab_prev.loc[('teste', melhor), 'R² fora da amostra (%)']:.1f}%); IC médio do ensemble no teste: "
      f"{tab_prev.loc[('teste', 'Ensemble'), 'IC médio (Spearman)']:.3f}.")
print(f"4. Confiança média nas visões da IA no teste (λ): {np.mean([lambdas[i] for i in DEC_TESTE]):.3f}.")
print(f"5. Menor volatilidade realizada da mínima variância no teste: {tab_ablacao.loc['Mínima variância']['Volatilidade a.a. (%)'].idxmin()}.")

# %% [markdown]
# **Como ler os resultados.** Três pontos orientam a interpretação:
# - *Previsão de quando × previsão de qual.* O R² fora da amostra mede se o modelo acerta o nível do retorno, que é em
#   grande parte comum a todo o setor. Uma carteira sempre 100% investida no setor só aproveita a **ordenação** entre os
#   ativos, medida pelo IC. Um modelo pode ter R² positivo e IC negativo, e nesse caso não ajuda a alocar.
# - *Maximizador de erros.* As carteiras que usam as previsões sem encolhimento (Tangente e Reward-to-Risk) concentram a
#   carteira em poucos ativos e giram muito. Um Sharpe pontual alto nessas condições pode vir de uma única aposta.
# - *Poder estatístico.* Com 24 trimestres, diferenças de Sharpe precisam ser grandes para serem distinguíveis do 1/N,
#   como já mostravam DeMiguel, Garlappi e Uppal (2009).

# %% [markdown]
# ## 8. Governança, pressupostos e limitações
#
# **Controles adotados.** (i) Universo escolhido com dados anteriores ao teste; (ii) hiperparâmetros e estimador de risco
# escolhidos só na validação; (iii) expurgo de 63 pregões entre treino e decisão; (iv) padronizações estimadas apenas no
# treino; (v) pesos do *ensemble* e confiança nas visões calculados só com previsões já realizadas; (vi) dados congelados e
# sementes fixas; (vii) regras de contingência documentadas e registradas quando acionadas; (viii) teste
# automático de vazamento de informação (Célula 9a).
#
# **Pressupostos.** Execução no fechamento do dia da decisão, sem impacto de mercado; custo proporcional fixo de 0,15% por
# unidade de *turnover*; equilíbrio do Black-Litterman com pesos iguais; CDI como taxa livre de risco.
#
# **Limitações.** (i) Viés de sobrevivência: empresas que deixaram a bolsa (como EDP Energias do Brasil, AES Tietê/AES
# Brasil e CESP) não têm dados no yfinance e não puderam disputar o ranking de liquidez; (ii) o yfinance não é fonte
# oficial e deixou de ajustar ao menos um evento societário, corrigido manualmente; (iii) um único setor, com alta
# correlação entre os ativos, limita os ganhos de diversificação; (iv) 24 rebalanceamentos em seis anos dão pouco poder
# estatístico às comparações; (v) os alvos de 63 dias se sobrepõem, o que reduz a quantidade efetiva de informação no
# treino; (vi) a escolha da grade de hiperparâmetros e o *ensemble* inicial usam a mesma validação.

# %% Célula 17: gravação dos resultados (usados no relatório)
ret_teste.assign(CDI=rf_teste).to_csv(f"{PASTA_RES}/retornos_diarios.csv")
pd.DataFrame([{"data": datas[i], "estrategia": e, **dict(zip(ATIVOS, alvos[e][i]))} for e in ESTRATEGIAS for i in DEC_TESTE]
             ).to_csv(f"{PASTA_RES}/pesos.csv", index=False)
largo.to_csv(f"{PASTA_RES}/previsoes.csv", index=False)
aval_risco.to_csv(f"{PASTA_RES}/avaliacao_risco.csv", index=False)
painel.to_csv(f"{PASTA_RES}/painel.csv")
tab_custos.to_csv(f"{PASTA_RES}/sensibilidade_custos.csv")
tab_ablacao.to_csv(f"{PASTA_RES}/ablacao_risco.csv")
tab_prev.to_csv(f"{PASTA_RES}/precisao_modelos.csv")
(rmse_val * 100).to_csv(f"{PASTA_RES}/grade_validacao.csv")
peso_df.to_csv(f"{PASTA_RES}/pesos_ensemble.csv")
json.dump({"estimador": ESTIMADOR, "cfg": {k: float(v) for k, v in CFG.items()},
           "lambdas": {datas[i].strftime("%Y-%m-%d"): v for i, v in lambdas.items()},
           "dec_val": [datas[i].strftime("%Y-%m-%d") for i in DEC_VAL], "dec_teste": [datas[i].strftime("%Y-%m-%d") for i in DEC_TESTE],
           "fantasmas": [d.strftime("%Y-%m-%d") for d in fantasmas], "recursos": [(str(a.date()), b, c) for a, b, c in recursos],
           "n_treino": {datas[i].strftime("%Y-%m-%d"): int(prev[prev.decisao == i].n_treino.iloc[0]) for i in DECISOES},
           "fim_nefin": nefin.index.max().strftime("%Y-%m-%d"), "variaveis": VARIAVEIS},
          open(f"{PASTA_RES}/resumo.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Resultados gravados em", PASTA_RES)
