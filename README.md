# CAD226 — Backtest avançado e seleção de modelos de IA

Atividade da disciplina CAD226 – Finanças Computacionais e Big Data (UFMG, 2026/2), Prof. Robert Aldo Iquiapaza.
Aluno: André Miranda Villaça.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andrevillaca25-code/cad226-backtest/blob/main/notebooks/CAD226_Backtest_IA.ipynb)

Backtest fora da amostra (2021–2026) de sete estratégias de alocação para as dez ações de energia elétrica e saneamento
mais negociadas da B3 entre 2013 e 2020, com rebalanceamento trimestral (63 pregões) e custos sobre o *turnover*.

| Item da atividade | Implementação |
|---|---|
| Universo e critério | 10 maiores volumes financeiros de 2013–2020 no setor, histórico completo, sem Cemig (usada no laboratório) |
| Risco e retorno alternativos | Ledoit-Wolf, EWMA e GARCH(1,1)-t; retorno esperado encolhido em direção ao equilíbrio, com confiança igual ao R² fora da amostra |
| Modelos de IA | XGBoost, SVR e LSTM, combinados em *ensemble* ponderado pelo erro passado |
| Rebalanceamento e fricções | trimestral, pesos que flutuam com os preços, custo de 0,15% por unidade de *turnover* e sensibilidade de 0 a 0,50% |
| Desempenho | retorno, volatilidade, Sharpe, queda máxima, CVaR, *turnover*, alfas CAPM e NEFIN, IC por *bootstrap* da diferença de Sharpe |

## Estrutura

- `notebooks/CAD226_Backtest_IA.ipynb` — notebook executado, com todas as saídas (abre direto no Colab pelo botão acima).
- `notebooks/fonte_notebook.py` — mesmo código em formato de script, com células `# %%`.
- `data/` — dados congelados: preços ajustados (yfinance), volume financeiro, CDI (Banco Central, SGS 12) e fatores do NEFIN.
- `relatorio/` — relatório em PDF e o gerador (`gerar.py`), que lê os resultados gravados pelo notebook.
- `scripts/` — coleta e congelamento dos dados, ranking de liquidez e conversão do notebook.

## Reprodução

No Colab, basta *Ambiente de execução → Executar tudo* (cerca de 10 minutos; só o pacote `arch` é instalado). O notebook lê os
dados congelados deste repositório. Localmente:

```bash
pip install numpy pandas scipy scikit-learn statsmodels xgboost arch torch matplotlib nbformat nbconvert ipykernel pypdf
python scripts/montar_notebook.py   # executa o notebook e grava resultados/
python relatorio/gerar.py           # gera o PDF (requer Edge ou Chrome)
```

A LSTM pode produzir números ligeiramente diferentes em outra versão do PyTorch; o relatório usa as saídas gravadas no notebook.
