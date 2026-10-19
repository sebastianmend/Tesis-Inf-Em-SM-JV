"""
scripts/generate_round_o_evidence.py

Genera results/round_O_evidence.txt en cumplimiento estricto de:
- Regla R30: Toda línea es stdout literal de un comando real o contenido literal de un archivo.
  Prohibido texto escrito dentro del script de evidencia (listas de strings, etiquetas de comando inventadas, paráfrasis).
  Si un comando no imprime nada, escribe "(sin salida)".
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
    out_evidence_path = REPO_ROOT / 'results/round_O_evidence.txt'
    lines = []

    # 1. Auditoría de timestamps y transcript (O2)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/audit_timestamps_o2.py']))

    # 2. Grep de 48.65% en round_K_notes.md (O2.b)
    lines.append(run_cmd(['git', 'grep', '--no-index', '-n', '48.65', '--', 'results/round_K_notes.md']))

    # 3. Auditoría de procedencia y comparación contra ensure_r13_metadata.py (O3)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/audit_provenance_round_n.py']))

    # 4. Contenido literal (cat) de los 5 diffs en results/diffs_N/ (O3)
    diff_files = [
        'results/diffs_N/final_model_metrics.diff',
        'results/diffs_N/e3_logit_adjustment_results.diff',
        'results/diffs_N/cv_test_statistical_report.diff',
        'results/diffs_N/three_families_statistical_comparison.diff',
        'results/diffs_N/edge_latency_benchmark.diff'
    ]
    for df in diff_files:
        lines.append(read_file_literal(df))

    # 5. Verificador oficial check_consistency_v6.py (O4)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/check_consistency_v6.py']))

    # 6. Prueba de sabotaje 15 en check_consistency_v6.py (R31)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/check_consistency_v6.py', '--sabotage', '15']))

    # 7. Conteo de archivos sueltos en el directorio raíz (O5)
    cmd_count = [
        PYTHON_EXE, '-c',
        'from pathlib import Path\n'
        'root_files = [p.name for p in Path(".").iterdir() if p.is_file()]\n'
        'print(f"Total de archivos sueltos en raiz: {len(root_files)}")\n'
        'for f in sorted(root_files):\n'
        '    print(f"  {f}")\n'
    ]
    lines.append(run_cmd(cmd_count))

    # 8. git status --porcelain results/ (O1)
    lines.append(run_cmd(['git', 'status', '--porcelain', 'results/']))

    # 9. Regeneración de round_K_scripts.diff (O6)
    lines.append(run_cmd([PYTHON_EXE, 'scripts/regenerate_round_k_scripts_diff.py']))

    full_evidence = "".join(lines)
    out_evidence_path.write_text(full_evidence, encoding='utf-8')
    print(f"Evidencia Ronda O generada exitosamente en {out_evidence_path} ({len(full_evidence.splitlines())} líneas)")

if __name__ == '__main__':
    main()
