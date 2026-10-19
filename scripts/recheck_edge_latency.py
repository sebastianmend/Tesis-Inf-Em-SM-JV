"""
scripts/recheck_edge_latency.py

Re-medición de latencia para Ronda Q:
- Metodología idéntica a Ronda H (benchmark_onnx_edge.py):
  * Modelo: models/final/best_model_trial21_seed42.onnx
  * Proveedor: CPUExecutionProvider
  * batch_size: 1 (input shape: [1, 3, 224, 224])
  * warmup: 25 corridas
  * benchmark: 250 corridas
- Ejecuta 3 corridas independientes.
- Antes de cada corrida imprime:
  * Los 8 procesos con más CPU (PowerShell Get-Process, literal).
  * onnxruntime.__version__, os.cpu_count(), ort.get_available_providers().
- Imprime mediana, p95, media y std de cada corrida.
- Escribe SOLO en results/final/edge_latency_recheck.json (archivo nuevo).
"""

import os
import sys
import json
import time
import subprocess
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import onnxruntime as ort

ONNX_MODEL_PATH = REPO_ROOT / 'models/final/best_model_trial21_seed42.onnx'
OUT_JSON_PATH = REPO_ROOT / 'results/final/edge_latency_recheck.json'

def print_top_processes():
    cmd = [
        'powershell', '-NoProfile', '-Command',
        'Get-Process | Sort-Object CPU -Descending | Select-Object -First 8 Id, ProcessName, CPU, WorkingSet | Format-Table -AutoSize'
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace')
    print("Top 8 procesos por consumo de CPU:")
    print(res.stdout.strip())

def run_single_benchmark(run_id):
    print(f"\n================================================================================")
    print(f"=== CORRIDA {run_id} DE 3: MEDICIÓN DE LATENCIA ONNX CPU ===")
    print(f"================================================================================")

    # 1. Procesos y entorno del sistema
    print_top_processes()
    print(f"\nEntorno de inferencia:")
    print(f"onnxruntime.__version__: {ort.__version__}")
    print(f"os.cpu_count(): {os.cpu_count()}")
    print(f"ort.get_available_providers(): {ort.get_available_providers()}")

    # 2. Sesión ONNX Runtime
    session_options = ort.SessionOptions()
    session = ort.InferenceSession(str(ONNX_MODEL_PATH), sess_options=session_options, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    # Tensor de entrada sintético (1, 3, 224, 224) float32
    np.random.seed(42 + run_id)
    dummy_np = np.random.randn(1, 3, 224, 224).astype(np.float32)

    # 3. Warmup (25 ejecuciones)
    print(f"\nEjecutando warmup (25 corridas)...")
    for _ in range(25):
        _ = session.run(None, {input_name: dummy_np})

    # 4. Benchmark (250 ejecuciones)
    print(f"Ejecutando benchmark cronometrado (250 corridas)...")
    latencies = []
    for _ in range(250):
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: dummy_np})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    med_ms = float(np.median(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    mean_ms = float(np.mean(latencies))
    std_ms = float(np.std(latencies))

    print(f"\nResultados Corrida {run_id}:")
    print(f"Mediana: {med_ms:.4f} ms")
    print(f"p95:     {p95_ms:.4f} ms")
    print(f"Media:   {mean_ms:.4f} ms")
    print(f"std:     {std_ms:.4f} ms")

    return {
        'run_id': run_id,
        'median_ms': med_ms,
        'p95_ms': p95_ms,
        'mean_ms': mean_ms,
        'std_ms': std_ms
    }

def main():
    print("=== RE-MEDICIÓN DE LATENCIA ONNX CPU (RONDA Q) ===")
    if not ONNX_MODEL_PATH.exists():
        raise FileNotFoundError(f"No existe el modelo ONNX en {ONNX_MODEL_PATH}")

    all_runs = []
    for r in range(1, 4):
        run_res = run_single_benchmark(r)
        all_runs.append(run_res)

    out_data = {
        'model_path': 'models/final/best_model_trial21_seed42.onnx',
        'provider': 'CPUExecutionProvider',
        'batch_size': 1,
        'warmup_runs': 25,
        'benchmark_runs': 250,
        'onnxruntime_version': ort.__version__,
        'cpu_count': os.cpu_count(),
        'available_providers': ort.get_available_providers(),
        'runs': all_runs,
        'summary': {
            'overall_median_of_medians_ms': float(np.median([r['median_ms'] for r in all_runs])),
            'overall_mean_of_medians_ms': float(np.mean([r['median_ms'] for r in all_runs]))
        }
    }

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)
    print(f"\nReporte completo guardado exitosamente en {OUT_JSON_PATH}")

if __name__ == '__main__':
    main()
