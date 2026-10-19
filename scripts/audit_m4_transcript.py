"""
scripts/audit_m4_transcript.py

Auditoría N1:
(a) Lee transcript_full.jsonl y extrae el contenido crudo de las líneas 8054, 8172 y 13484.
(b) Ejecuta git grep -n "48.65" -- results/round_K_notes.md y muestra su salida.
Cumple estrictamente R30.
"""

import sys
import subprocess
from pathlib import Path

TRANSCRIPT_PATH = Path(r"C:\Users\Usuario\.gemini\antigravity-ide\brain\742dba0c-27cb-4e9a-8184-0d52f6e7238c\.system_generated\logs\transcript_full.jsonl")

def main():
    if not TRANSCRIPT_PATH.exists():
        print("no verificable")
        return

    target_lines = {8054, 8172, 13484}
    found_lines = {}
    
    with open(TRANSCRIPT_PATH, 'r', encoding='utf-8', errors='replace') as f:
        for idx, line in enumerate(f, 1):
            if idx in target_lines:
                found_lines[idx] = line.rstrip('\r\n')
                if len(found_lines) == len(target_lines):
                    break

    for l_no in sorted(target_lines):
        content = found_lines.get(l_no, "")
        if not content:
            print(f"Línea {l_no}: (no encontrada)")
            continue
        if len(content) > 800:
            print(f"Línea {l_no}: {content[:800]}... [truncado]")
        else:
            print(f"Línea {l_no}: {content}")

    # Ejecutar git grep
    cmd = ["git", "grep", "--no-index", "-n", "48.65", "--", "results/round_K_notes.md"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace')
    if res.stdout.strip():
        print(res.stdout.strip())
    else:
        print("(sin salida)")

if __name__ == '__main__':
    main()
