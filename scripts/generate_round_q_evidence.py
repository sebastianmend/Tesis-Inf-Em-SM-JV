"""
scripts/generate_round_q_evidence.py

Genera results/round_Q_evidence.txt en cumplimiento estricto de:
- Regla R30: Toda línea de results/round_Q_evidence.txt es stdout literal de un comando real
  o contenido literal de un archivo. Prohibido texto escrito dentro del script de evidencia
  (listas de strings, etiquetas de comando inventadas, paráfrasis). Si un comando no imprime nada,
  escribe "(sin salida)".
"""

import os
import sys
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable
VENV_PYTHON = REPO_ROOT / 'venv/Scripts/python.exe'
if not VENV_PYTHON.exists():
    VENV_PYTHON = PYTHON_EXE

def run_cmd(cmd_list, env_override=None):
    """Ejecuta un comando real y retorna su stdout literal sin adornos ni paráfrasis."""
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    if env_override:
        env.update(env_override)
    res = subprocess.run(
        cmd_list,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
        errors='replace'
    )
    stdout = res.stdout
    if not stdout:
        return "(sin salida)\n"
    if not stdout.endswith('\n'):
        stdout += '\n'
    return stdout

def read_file_literal(filepath):
    """Lee el contenido íntegro y literal de un archivo."""
    p = REPO_ROOT / filepath
    if not p.exists():
        return "(sin salida)\n"
    content = p.read_text(encoding='utf-8', errors='replace')
    if not content.endswith('\n'):
        content += '\n'
    return content

def main():
    out_evidence_path = REPO_ROOT / 'results/round_Q_evidence.txt'
    lines = []

    # 1. Q1: Contenido literal de reports/fase7.md
    lines.append(read_file_literal('reports/fase7.md'))

    # 2. Q1: Líneas con "CUMPLIDO" en reports/fase7.md
    lines.append(run_cmd(['git', 'grep', '--no-index', '-n', 'CUMPLIDO', '--', 'reports/fase7.md']))

    # 3. Q1: Script generador de reports/fase7.md
    lines.append(run_cmd(['git', 'grep', '--no-index', '-n', 'fase7', '--', 'scripts/']))

    # 4. Q1: Verificación de cobertura en check_consistency_v6.py
    lines.append(run_cmd([PYTHON_EXE, 'scripts/audit_q1.py']))

    # 5. Q2: Re-medición de latencia ONNX CPU (3 corridas)
    lines.append(run_cmd([str(VENV_PYTHON), 'scripts/recheck_edge_latency.py']))

    # 6. Q3.b: Tamaños exactos con os.stat (bytes, MiB, MB)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/audit_q3_bytes.py']))

    # 7. Q3.c: Búsqueda literal de términos subjetivos en round_O_notes.md
    lines.append(run_cmd(['git', 'grep', '--no-index', '-n', '-E', 'fehacientemente|demostrada|Demostración', '--', 'results/round_O_notes.md']))

    # 8. Q3.d: Trazabilidad de 118.52 ms en results/ y scripts/
    lines.append(run_cmd(['git', 'grep', '--no-index', '-n', '118.52', '--', 'results/', 'scripts/']))

    # 9. Q4: Ejecución del verificador oficial check_consistency_v6.py
    lines.append(run_cmd([PYTHON_EXE, 'scripts/check_consistency_v6.py']))

    full_evidence = "".join(lines)
    out_evidence_path.write_text(full_evidence, encoding='utf-8')
    print(f"Evidencia Ronda Q generada exitosamente en {out_evidence_path} ({len(full_evidence.splitlines())} líneas)")

if __name__ == '__main__':
    main()
