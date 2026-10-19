"""
scripts/audit_p3.py

Auditoría para P3 (Lenguaje y comprobación de transcript / Round K evidence):
- Imprime literal las líneas del transcript_full.jsonl con step_index 16862 y 16872.
- Imprime literal las líneas de transcript_full.jsonl en los números de línea 16862 y 16872
  (step_index 16283 y 16293) donde se invocó replace_file_content para agregar backend: pytorch_gpu_tf32.
- Imprime literal las líneas 103 y 106 de results/round_K_evidence.txt.
"""

import sys
import json
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_PATH = Path('C:/Users/Usuario/.gemini/antigravity-ide/brain/742dba0c-27cb-4e9a-8184-0d52f6e7238c/.system_generated/logs/transcript_full.jsonl')
ROUND_K_EV_PATH = REPO_ROOT / 'results/round_K_evidence.txt'

def main():
    print("=== AUDITORÍA P3: COMPROBACIÓN DE TRANSCRIPT Y EVIDENCIA ROUND K ===")
    
    # 1. step_index 16862 y 16872 en transcript_full.jsonl
    print("\n--- 1. Líneas de transcript_full.jsonl con step_index 16862 y 16872 ---")
    if TRANSCRIPT_PATH.exists():
        found_steps = {}
        with open(TRANSCRIPT_PATH, 'r', encoding='utf-8', errors='replace') as f:
            for idx, line in enumerate(f, 1):
                if '"step_index":16862,' in line or '"step_index":16872,' in line:
                    d = json.loads(line)
                    si = d.get('step_index')
                    if si in (16862, 16872):
                        found_steps[si] = (idx, line.strip())
        for si in [16862, 16872]:
            if si in found_steps:
                l_no, raw = found_steps[si]
                # Si pasa de 800 caracteres, truncar
                raw_disp = raw if len(raw) <= 800 else raw[:800] + '... [truncado]'
                print(f"transcript_full.jsonl (step_index {si}, línea {l_no}): {raw_disp}")
            else:
                print(f"step_index {si}: [NO ENCONTRADO]")
    else:
        print("[NO VERIFICADO EN ESTA RONDA: transcript_full.jsonl no accesible]")

    # 2. Líneas 16862 y 16872 de transcript_full.jsonl (donde ocurrió replace_file_content)
    print("\n--- 2. Contenido crudo de transcript_full.jsonl en números de línea 16862 y 16872 ---")
    if TRANSCRIPT_PATH.exists():
        found_lines = {}
        with open(TRANSCRIPT_PATH, 'r', encoding='utf-8', errors='replace') as f:
            for idx, line in enumerate(f, 1):
                if idx in (16862, 16872):
                    found_lines[idx] = line.strip()
        for l_no in [16862, 16872]:
            if l_no in found_lines:
                raw = found_lines[l_no]
                raw_disp = raw if len(raw) <= 800 else raw[:800] + '... [truncado]'
                print(f"transcript_full.jsonl:L{l_no}: {raw_disp}")
            else:
                print(f"línea {l_no}: [NO ENCONTRADA]")
    else:
        print("[NO VERIFICADO EN ESTA RONDA: transcript_full.jsonl no accesible]")

    # 3. Líneas 103 y 106 de results/round_K_evidence.txt
    print("\n--- 3. Líneas 103 y 106 de results/round_K_evidence.txt ---")
    if ROUND_K_EV_PATH.exists():
        k_lines = ROUND_K_EV_PATH.read_text(encoding='utf-8', errors='replace').splitlines()
        print(f"results/round_K_evidence.txt:103: {k_lines[102]}")
        print(f"results/round_K_evidence.txt:106: {k_lines[105]}")
    else:
        print("[NO VERIFICADO EN ESTA RONDA: results/round_K_evidence.txt no existe]")

if __name__ == '__main__':
    main()
