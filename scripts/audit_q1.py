"""
scripts/audit_q1.py

Auditoría para Q1:
Imprime las líneas de scripts/check_consistency_v6.py que definen los archivos cubiertos
por el verificador (report_files), demostrando si cubre o no reports/fase7.md.
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFIER_PATH = REPO_ROOT / 'scripts/check_consistency_v6.py'

def main():
    print("=== AUDITORÍA Q1: COBERTURA DE REPORTES EN check_consistency_v6.py ===")
    lines = VERIFIER_PATH.read_text(encoding='utf-8', errors='replace').splitlines()

    print("\n--- Definición de report_files (función check_all_manifest_and_consistency) ---")
    for idx in range(693, 702):
        print(f"scripts/check_consistency_v6.py:{idx+1}: {lines[idx]}")

    print("\n--- Definición de report_files (función check_report_consistency_detailed) ---")
    for idx in range(1369, 1378):
        print(f"scripts/check_consistency_v6.py:{idx+1}: {lines[idx]}")

if __name__ == '__main__':
    main()
