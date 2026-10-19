"""
scripts/generate_round_n_evidence.py

Generador de results/round_N_evidence.txt en cumplimiento estricto de R30:
Toda línea es stdout literal de un comando real o contenido literal de un archivo.
Prohibido texto escrito dentro del script de evidencia (listas de strings, etiquetas
de comando inventadas, paráfrasis). Si un comando no imprime nada, escribe "(sin salida)".
"""

import sys
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable

def run_real_command(cmd, cwd=None):
    if cwd is None:
        cwd = str(REPO_ROOT)
    env = subprocess.os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    res = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
        errors='replace'
    )
    # R30: stdout literal de comando real
    out = res.stdout
    if not out or not out.strip():
        return "(sin salida)\n"
    if not out.endswith('\n'):
        out += '\n'
    return out

def main():
    evidence_path = REPO_ROOT / 'results/round_N_evidence.txt'
    chunks = []

    # 1. N1: Auditoría de transcript y 48.65
    chunks.append(run_real_command([PYTHON_EXE, 'scripts/audit_m4_transcript.py']))

    # 2. N2: Paridad real de hiperparámetros
    chunks.append(run_real_command([PYTHON_EXE, 'scripts/audit_trial21_exact_parity.py']))

    # N2 Mutación (R31): Demostración de falla con script alterado
    chunks.append(run_real_command([PYTHON_EXE, 'scripts/audit_trial21_exact_parity.py', '--script-path', 'scratch/mutated_train_exact_trial21.py']))

    # 3. N3: Flips de argmax entre backends
    chunks.append(run_real_command([PYTHON_EXE, 'scripts/generate_backend_flips.py']))

    # N3: Grep de índices 219, 2258, 2725 en los 6 informes
    chunks.append(run_real_command([
        'git', 'grep', '--no-index', '-n', '-E', '(219|2258|2725)', '--',
        'reports/fase3.md', 'reports/fase4.md', 'reports/fase5.md',
        'reports/fase6.md', 'reports/resumen_ejecutivo.md', 'reports/informe_final_consolidado.md'
    ]))

    # 4. N4 y N6: Verificador de consistencia v6 (cobertura 6 informes, R13 campos presentes, R27 calculada)
    chunks.append(run_real_command([PYTHON_EXE, 'scripts/check_consistency_v6.py']))

    # N6.c: Sabotaje 15 (R31 mutación que quita PyTorch de línea con 0.3983)
    chunks.append(run_real_command([PYTHON_EXE, 'scripts/check_consistency_v6.py', '--sabotage', '15']))

    # 5. N5: Auditoría de procedencia vs backup y diffs literales
    chunks.append(run_real_command([PYTHON_EXE, 'scripts/audit_provenance_round_n.py']))

    # 6. N7: Git status de la raíz
    chunks.append(run_real_command(['git', 'status', '--porcelain', '.']))

    # 7. N7: Regeneración de round_K_scripts.diff
    chunks.append(run_real_command([PYTHON_EXE, 'scripts/regenerate_round_k_scripts_diff.py']))

    # 8. Contenido literal de results/final/backend_flips.json
    flips_json_path = REPO_ROOT / 'results/final/backend_flips.json'
    if flips_json_path.exists():
        chunks.append(flips_json_path.read_text(encoding='utf-8') + '\n')

    evidence_text = "".join(chunks)
    evidence_path.write_text(evidence_text, encoding='utf-8')
    print(f"Evidencia Ronda N generada exitosamente en {evidence_path} ({len(evidence_text.splitlines())} líneas)")

if __name__ == '__main__':
    main()
