"""
scripts/resolve_evidence_citations.py

Cumplimiento estricto de Regla R32:
Cada cita [EVIDENCIA: archivo:línea] la calcula este script buscando la cadena
en el archivo y devolviendo el número de línea exacto (1-indexed).
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

def find_citation(rel_file, query, allow_multiple=False):
    p = REPO_ROOT / rel_file
    if not p.exists():
        return f"[EVIDENCIA NO ENCONTRADA: {rel_file} no existe]"
    lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
    matches = []
    for idx, l in enumerate(lines, 1):
        if query in l:
            matches.append(idx)
    if not matches:
        return f"[EVIDENCIA NO ENCONTRADA: '{query}' en {rel_file}]"
    if allow_multiple:
        line_str = f"{matches[0]}-{matches[-1]}" if len(matches) > 1 else str(matches[0])
    else:
        line_str = str(matches[0])
    return f"[EVIDENCIA: {rel_file}:{line_str}]"

if __name__ == '__main__':
    # Pruebas rápidas
    print(find_citation('results/final/backend_flips.json', 'raf_test'))
    print(find_citation('results/final/backend_flips.json', 'fer_test'))
