"""
scripts/audit_p4.py

Auditoría para P4 (Latencia y discrepancias):
a) Imprime las claves y valores de latencia, paridad, tamaño y metadatos de:
   - results/final/edge_latency_benchmark.json (actual)
   - backup/round_H_final/results/final/edge_latency_benchmark.json (backup)
c) Imprime la fila de results/tables/edge_onnx_benchmark_master.csv de la que salen 8.68 y 10.44.
"""

import sys
import json
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = Path(__file__).resolve().parent.parent

ACTUAL_PATH = REPO_ROOT / 'results/final/edge_latency_benchmark.json'
BACKUP_PATH = REPO_ROOT / 'backup/round_H_final/results/final/edge_latency_benchmark.json'
CSV_PATH = REPO_ROOT / 'results/tables/edge_onnx_benchmark_master.csv'

def print_json_details(label, path):
    print(f"=== {label} ({path.relative_to(REPO_ROOT).as_posix()}) ===")
    if not path.exists():
        print(f"[NO EXISTE: {path}]")
        return
    data = json.loads(path.read_text(encoding='utf-8', errors='replace'))
    # Imprimir claves y valores relevantes solicitados en P4
    print(f"model_name: {data.get('model_name')}")
    print(f"file_sizes_mb: {json.dumps(data.get('file_sizes_mb'), indent=2)}")
    print(f"parity_check: {json.dumps(data.get('parity_check'), indent=2)}")
    print(f"onnx_runtime_cpu: {json.dumps(data.get('onnx_runtime_cpu'), indent=2)}")
    print(f"pytorch_gpu: {json.dumps(data.get('pytorch_gpu'), indent=2)}")
    print(f"generated_by: {data.get('generated_by')}")
    print(f"generated_at: {data.get('generated_at')}")

def print_csv_row():
    print(f"\n=== FILA DE results/tables/edge_onnx_benchmark_master.csv ===")
    if not CSV_PATH.exists():
        print(f"[NO EXISTE: {CSV_PATH}]")
        return
    lines = CSV_PATH.read_text(encoding='utf-8', errors='replace').splitlines()
    if len(lines) >= 1:
        print(f"Header: {lines[0]}")
    if len(lines) >= 2:
        print(f"Fila 1: {lines[1]}")

def main():
    print_json_details("ACTUAL", ACTUAL_PATH)
    print()
    print_json_details("BACKUP ROUND H", BACKUP_PATH)
    print_csv_row()

if __name__ == '__main__':
    main()
