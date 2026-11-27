"""Converte notebooks/fonte_notebook.py (células '# %%') em .ipynb e o executa, gravando as saídas.

Uso: python scripts/montar_notebook.py [--sem-executar]
"""
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

RAIZ = Path(__file__).resolve().parents[1]
FONTE = RAIZ / "notebooks" / "fonte_notebook.py"
DESTINO = RAIZ / "notebooks" / "CAD226_Backtest_IA.ipynb"


def celulas(texto: str):
    blocos, atual, tipo = [], [], None
    for linha in texto.splitlines():
        if linha.startswith("# %%"):
            if tipo:
                blocos.append((tipo, atual))
            resto = linha[4:].strip()
            if resto.startswith("[markdown]"):
                tipo, atual = "md", []
            else:
                tipo, atual = "code", ([f"# {resto}"] if resto else [])
            continue
        atual.append(linha)
    if tipo:
        blocos.append((tipo, atual))
    for tipo, linhas in blocos:
        while linhas and not linhas[-1].strip():
            linhas.pop()
        if tipo == "md":
            yield nbformat.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in linhas))
        else:
            yield nbformat.v4.new_code_cell("\n".join(linhas))


nb = nbformat.v4.new_notebook()
nb.cells = list(celulas(FONTE.read_text(encoding="utf-8")))
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}, "colab": {"provenance": [], "toc_visible": True}}
if "--sem-executar" not in sys.argv:
    ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(RAIZ)}})
nbformat.write(nb, DESTINO)
print(DESTINO, len(nb.cells), "células")
