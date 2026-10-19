"""
scripts/audit_p6.py

Auditoría para P6:
Imprime literal las líneas de scripts/check_consistency_v6.py donde se obtienen:
- 3.3604
- 0.7639
- 0.3983
- 0.0363
- 0.3099
con formato archivo:línea y contenido literal.
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_FILE = REPO_ROOT / 'scripts/check_consistency_v6.py'

def main():
    print("=== AUDITORÍA P6: LÍNEAS DE OBTENCIÓN EN check_consistency_v6.py ===")
    lines = TARGET_FILE.read_text(encoding='utf-8', errors='replace').splitlines()
    
    # Rango de interés: líneas 1144 a 1168 (1-indexed)
    start_line = 1144
    end_line = 1168
    for idx in range(start_line - 1, end_line):
        l_no = idx + 1
        content = lines[idx]
        print(f"scripts/check_consistency_v6.py:{l_no}: {content}")

if __name__ == '__main__':
    main()
