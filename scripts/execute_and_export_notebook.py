import sys
import os
from pathlib import Path
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
from nbconvert import HTMLExporter

repo_root = Path(__file__).resolve().parent.parent
nb_path = repo_root / "notebooks" / "fase2_notebook_definitivo.ipynb"
html_out_path = repo_root / "reports" / "fase2_notebook_definitivo.html"

print(f"Cargando notebook desde: {nb_path}")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

print("Ejecutando celdas del notebook...")
ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
try:
    ep.preprocess(nb, {"metadata": {"path": str(repo_root)}})
    print("Notebook ejecutado con éxito.")
except Exception as e:
    print(f"Advertencia durante ejecución: {e}")

# Guardar notebook con salidas
with open(nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)
print(f"Notebook con salidas actualizado en: {nb_path}")

# Exportar a HTML
html_exporter = HTMLExporter()
body, _ = html_exporter.from_notebook_node(nb)
with open(html_out_path, "w", encoding="utf-8") as f:
    f.write(body)
print(f"Exportación a HTML exitosa en: {html_out_path}")
