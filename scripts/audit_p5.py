"""
scripts/audit_p5.py

Auditoría para P5 (Clasificación de archivos en la raíz del repositorio):
Clasifica por script los 40 archivos de la raíz en:
(a) proyecto
(b) sensibles/binarios (.env, optuna_fase_b.db)
(c) restos
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = Path(__file__).resolve().parent.parent

# Definición de categorías
PROJECT_FILES = {
    '.gitignore',
    'PROMPT.md',
    'README.md',
    'app.py',
    'fase2_notebook_final_consolidado.ipynb',
    'optuna_search_fase_b.ipynb',
    'requirements.txt',
    'utils_hpo.py',
}

SENSITIVE_BINARY_FILES = {
    '.env',
    'optuna_fase_b.db',
}

def main():
    root_files = sorted([f.name for f in REPO_ROOT.iterdir() if f.is_file()])
    total = len(root_files)
    print(f"=== AUDITORÍA P5: CLASIFICACIÓN DE ARCHIVOS EN RAÍZ ===")
    print(f"Total de archivos detectados en la raíz: {total}")

    cat_a = [f for f in root_files if f in PROJECT_FILES]
    cat_b = [f for f in root_files if f in SENSITIVE_BINARY_FILES]
    cat_c = [f for f in root_files if f not in PROJECT_FILES and f not in SENSITIVE_BINARY_FILES]

    print(f"\n(a) Archivos de proyecto ({len(cat_a)} archivos):")
    for f in cat_a:
        print(f"  - {f}")

    print(f"\n(b) Archivos sensibles/binarios ({len(cat_b)} archivos):")
    for f in cat_b:
        print(f"  - {f}")

    print(f"\n(c) Archivos de restos ({len(cat_c)} archivos):")
    for f in cat_c:
        print(f"  - {f}")

    # Verificación de integridad de la suma
    assert len(cat_a) + len(cat_b) + len(cat_c) == total, "Discrepancia en la suma de categorías"
    print(f"\nVerificación: {len(cat_a)} (proyecto) + {len(cat_b)} (sensibles/binarios) + {len(cat_c)} (restos) = {total} archivos en total.")

if __name__ == '__main__':
    main()
