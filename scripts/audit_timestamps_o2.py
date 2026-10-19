"""
scripts/audit_timestamps_o2.py

Calcula y presenta de forma auditable (Ronda O, Tarea O2):
1. created_at de las líneas 8054 y 8172 de transcript_full.jsonl en UTC y convertido a hora local (-05:00).
2. Texto literal de la línea 8172 (step_index 7584).
3. Fecha y hora de modificación (os.stat().st_mtime) de:
   - models/final/best_model_trial21_seed42.pth
   - results/final/train_log_trial21_seed42.csv
4. Verificación de 48.65% en transcript (línea 13484, step_index 12902, recall Disgust tau=0.25).
"""

import os
import json
import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_PATH = Path('C:/Users/Usuario/.gemini/antigravity-ide/brain/742dba0c-27cb-4e9a-8184-0d52f6e7238c/.system_generated/logs/transcript_full.jsonl')

def main():
    print("=== AUDITORÍA O2: TIMESTAMPS DE ENTRENAMIENTO Y CHECKPOINT ===")
    
    # 1. Leer transcript
    lines_target = {8054: None, 8172: None, 13484: None}
    if TRANSCRIPT_PATH.exists():
        with open(TRANSCRIPT_PATH, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f, 1):
                if idx in lines_target:
                    lines_target[idx] = line.strip()
    else:
        print("no verificable")
        return

    # Línea 8054
    d_8054 = json.loads(lines_target[8054])
    utc_8054 = d_8054.get('created_at')
    dt_8054_utc = datetime.datetime.fromisoformat(utc_8054.replace('Z', '+00:00'))
    dt_8054_local = dt_8054_utc.astimezone()

    # Línea 8172
    d_8172 = json.loads(lines_target[8172])
    utc_8172 = d_8172.get('created_at')
    dt_8172_utc = datetime.datetime.fromisoformat(utc_8172.replace('Z', '+00:00'))
    dt_8172_local = dt_8172_utc.astimezone()

    print(f"Línea 8054 (Paso {d_8054.get('step_index')}): created_at UTC={utc_8054} | Local={dt_8054_local}")
    print(f"Línea 8172 (Paso {d_8172.get('step_index')}): created_at UTC={utc_8172} | Local={dt_8172_local}")
    print(f"Texto literal línea 8172: {lines_target[8172]}")

    # 2. os.stat de archivos
    print("\n=== TIMESTAMPS DE MODIFICACIÓN EN DISCO (OS.STAT) ===")
    pth_file = REPO_ROOT / 'models/final/best_model_trial21_seed42.pth'
    log_file = REPO_ROOT / 'results/final/train_log_trial21_seed42.csv'

    st_pth = os.stat(pth_file)
    dt_pth_local = datetime.datetime.fromtimestamp(st_pth.st_mtime).astimezone()

    st_log = os.stat(log_file)
    dt_log_local = datetime.datetime.fromtimestamp(st_log.st_mtime).astimezone()

    print(f"models/final/best_model_trial21_seed42.pth: mtime={dt_pth_local} (epoch={st_pth.st_mtime})")
    print(f"results/final/train_log_trial21_seed42.csv: mtime={dt_log_local} (epoch={st_log.st_mtime})")

    # 3. Línea 13484 (Disgust recall tau=0.25)
    d_13484 = json.loads(lines_target[13484])
    print(f"\n=== VERIFICACIÓN 48.65% EN TRANSCRIPT ===")
    print(f"Línea 13484 (Paso {d_13484.get('step_index')}): created_at UTC={d_13484.get('created_at')}")
    print(f"Texto literal (truncado a 300 caracteres): {lines_target[13484][:300]}")

if __name__ == '__main__':
    main()
