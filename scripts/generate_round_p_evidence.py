"""
scripts/generate_round_p_evidence.py

Genera results/round_P_evidence.txt en cumplimiento estricto de:
- Regla R30: Toda línea de results/round_P_evidence.txt es stdout literal de un comando real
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
    out_evidence_path = REPO_ROOT / 'results/round_P_evidence.txt'
    lines = []

    # 1. Auditoría P1 (Lista blanca) y P2 (Fila edge_latency_benchmark.json)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/audit_p1_p2.py']))

    # 2. Auditoría P3 (Transcript lines step_index 16862/16872 y Round K evidence)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/audit_p3.py']))

    # 3. Auditoría P4 (Latencias actual vs backup y fila CSV master)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/audit_p4.py']))

    # 4. Grep en reports/*.md de latencias y edge_latency_benchmark (P4 b)
    lines.append(run_cmd([
        'git', 'grep', '--no-index', '-n',
        '-e', '125.18',
        '-e', '8.68',
        '-e', '10.44',
        '-e', '33.87',
        '-e', 'edge_latency_benchmark',
        '--', 'reports/*.md'
    ]))

    # 5. Auditoría P5 (Clasificación de los 40 archivos de la raíz)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/audit_p5.py']))

    # 6. git check-ignore -v .env optuna_fase_b.db (P5)
    lines.append(run_cmd(['git', 'check-ignore', '-v', '.env', 'optuna_fase_b.db']))

    # 7. Contenido literal de .gitignore (cat .gitignore) (P5)
    lines.append(read_file_literal('.gitignore'))

    # 8. Auditoría P6 (Líneas de check_consistency_v6.py para 3.3604, 0.7639, 0.3983, 0.0363, 0.3099)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/audit_p6.py']))

    full_evidence = "".join(lines)
    out_evidence_path.write_text(full_evidence, encoding='utf-8')
    print(f"Evidencia Ronda P generada exitosamente en {out_evidence_path} ({len(full_evidence.splitlines())} líneas)")

if __name__ == '__main__':
    main()
