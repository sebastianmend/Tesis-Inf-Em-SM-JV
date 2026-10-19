"""
scripts/audit_p1_p2.py

Auditoría para P1 (Lista blanca) y P2 (Fila edge_latency_benchmark.json):
P1:
- Lee por script la línea 311 de results/round_O_evidence.txt.
- Calcula por script el total de entradas en WHITELIST_ENTRIES de check_consistency_v6.py.
- Calcula por script el total de tokens ÚNICOS en WHITELIST (set).
- Identifica los tokens repetidos (1, 2 y 4) y sus frecuencias.
P2:
- Lee por script el contenido literal de la fila edge_latency_benchmark.json en la tabla
  de procedencia de results/round_O_evidence.txt (línea 118).
"""

import sys
from pathlib import Path
from collections import Counter

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.check_consistency_v6 import WHITELIST_ENTRIES, WHITELIST

def main():
    print("=== AUDITORÍA P1: LISTA BLANCA ===")
    ev_o_path = REPO_ROOT / 'results/round_O_evidence.txt'
    lines_o = ev_o_path.read_text(encoding='utf-8', errors='replace').splitlines()

    # Línea 311 (índice 310)
    line_311 = lines_o[310]
    print(f"Línea 311 de results/round_O_evidence.txt: {line_311}")

    total_entries = len(WHITELIST_ENTRIES)
    total_unique = len(WHITELIST)
    print(f"Total de entradas en WHITELIST_ENTRIES: {total_entries}")
    print(f"Total de tokens ÚNICOS en WHITELIST: {total_unique}")

    counts = Counter([tok for tok, _ in WHITELIST_ENTRIES])
    repeated = {k: v for k, v in counts.items() if v > 1}
    for tok, cnt in sorted(repeated.items()):
        print(f"Token repetido: '{tok}' aparece {cnt} veces en WHITELIST_ENTRIES")

    print("\n=== AUDITORÍA P2: FILA edge_latency_benchmark.json ===")
    line_118 = lines_o[117]
    print(f"Línea 118 de results/round_O_evidence.txt: {line_118}")

if __name__ == '__main__':
    main()
