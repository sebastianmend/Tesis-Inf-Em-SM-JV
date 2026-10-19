import os
import sys
import json
import time
from pathlib import Path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import torch
import onnxruntime as ort
from scripts.train_final_model import HybridFERModelV2

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    print("=== BENCHMARK DE PARIDAD Y LATENCIA EDGE (FASE 5.3) ===")

    pth_path = Path('models/final/best_model_trial21_seed42.pth')
    onnx_path = Path('models/final/best_model_trial21_seed42.onnx')

    # 1. Parámetros y tamaño
    model = HybridFERModelV2(num_classes=7, dropout_p=0.3606)
    model.load_state_dict(torch.load(pth_path, map_location='cpu'))
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pth_size_mb = os.path.getsize(pth_path) / (1024 * 1024)
    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    print(f"Parámetros totales: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Tamaño Checkpoint PyTorch: {pth_size_mb:.2f} MB")
    print(f"Tamaño Modelo ONNX: {onnx_size_mb:.2f} MB")

    # 2. Verificación de paridad numérica PyTorch CPU vs ONNX Runtime CPU
    print("\nVerificando paridad numérica PyTorch CPU vs ONNX Runtime CPU...")
    ort_session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    dummy_input = torch.randn(1, 3, 224, 224)
    dummy_np = dummy_input.numpy()

    with torch.no_grad():
        pt_logits = model(dummy_input).numpy()
    ort_logits = ort_session.run(None, {'input': dummy_np})[0]

    from scipy.special import softmax
    pt_probs = softmax(pt_logits, axis=1)
    ort_probs = softmax(ort_logits, axis=1)

    max_diff_logits = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_diff_logits = float(np.mean(np.abs(pt_logits - ort_logits)))
    max_diff_probs = float(np.max(np.abs(pt_probs - ort_probs)))
    argmax_match = bool(np.argmax(pt_logits) == np.argmax(ort_logits))

    print(f"Diferencia máxima en Logits (L_inf):       {max_diff_logits:.2e}")
    print(f"Diferencia máxima en Probabilidades (L_inf): {max_diff_probs:.2e}")
    print(f"Coincidencia exacta de Argmax:             {argmax_match}")

    assert max_diff_probs < 1e-4, f"Fallo de paridad en probabilidades: {max_diff_probs} >= 1e-4"
    assert argmax_match, "Fallo: la clase predicha difiere entre PyTorch y ONNX"
    print("-> PARIDAD NUMÉRICA EN PROBABILIDADES (< 1e-4) Y CLASIFICACIÓN VERIFICADA EXITOSAMENTE.")

    # 3. Latencia ONNX Runtime CPU (batch=1)
    print("\nEjecutando medición de latencia en CPU (ONNX Runtime, batch=1, 25 warmup, 250 mediciones)...")
    for _ in range(25):
        _ = ort_session.run(None, {'input': dummy_np})

    latencies_onnx_cpu = []
    for _ in range(250):
        t0 = time.perf_counter()
        _ = ort_session.run(None, {'input': dummy_np})
        latencies_onnx_cpu.append((time.perf_counter() - t0) * 1000.0)

    med_onnx_cpu = float(np.median(latencies_onnx_cpu))
    p95_onnx_cpu = float(np.percentile(latencies_onnx_cpu, 95))
    mean_onnx_cpu = float(np.mean(latencies_onnx_cpu))
    std_onnx_cpu = float(np.std(latencies_onnx_cpu))
    print(f"ONNX CPU Latencia: Mediana = {med_onnx_cpu:.2f} ms | P95 = {p95_onnx_cpu:.2f} ms | Media = {mean_onnx_cpu:.2f} ± {std_onnx_cpu:.2f} ms")

    # 4. Latencia PyTorch GPU (batch=1) si CUDA está disponible
    gpu_metrics = {}
    if torch.cuda.is_available():
        print("\nEjecutando medición de latencia en GPU (PyTorch CUDA, batch=1, con cuda.synchronize())...")
        device_gpu = torch.device('cuda')
        model_gpu = HybridFERModelV2(num_classes=7, dropout_p=0.3606).to(device_gpu)
        model_gpu.load_state_dict(torch.load(pth_path, map_location=device_gpu))
        model_gpu.eval()
        dummy_gpu = dummy_input.to(device_gpu)

        for _ in range(25):
            with torch.no_grad():
                _ = model_gpu(dummy_gpu)
        torch.cuda.synchronize()

        latencies_gpu = []
        for _ in range(250):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model_gpu(dummy_gpu)
            torch.cuda.synchronize()
            latencies_gpu.append((time.perf_counter() - t0) * 1000.0)

        med_gpu = float(np.median(latencies_gpu))
        p95_gpu = float(np.percentile(latencies_gpu, 95))
        mean_gpu = float(np.mean(latencies_gpu))
        std_gpu = float(np.std(latencies_gpu))
        print(f"PyTorch GPU Latencia: Mediana = {med_gpu:.2f} ms | P95 = {p95_gpu:.2f} ms | Media = {mean_gpu:.2f} ± {std_gpu:.2f} ms")
        gpu_metrics = {
            'device': torch.cuda.get_device_name(0),
            'batch_size': 1,
            'median_ms': med_gpu,
            'p95_ms': p95_gpu,
            'mean_ms': mean_gpu,
            'std_ms': std_gpu
        }

    # 5. Guardar reporte
    out_file = Path('results/final/edge_latency_benchmark.json')
    report = {
        'model_name': 'Trial 21 (Final Seed 42)',
        'parameters': {
            'total': total_params,
            'trainable': trainable_params
        },
        'file_sizes_mb': {
            'pytorch_pth': pth_size_mb,
            'onnx': onnx_size_mb
        },
        'parity_check': {
            'max_diff_logits': max_diff_logits,
            'mean_diff_logits': mean_diff_logits,
            'max_diff_probs': max_diff_probs,
            'argmax_match': argmax_match,
            'verified': bool(max_diff_probs < 1e-4 and argmax_match)
        },
        'onnx_runtime_cpu': {
            'device': 'CPU (ONNX Runtime CPUExecutionProvider)',
            'batch_size': 1,
            'warmup_runs': 25,
            'benchmark_runs': 250,
            'median_ms': med_onnx_cpu,
            'p95_ms': p95_onnx_cpu,
            'mean_ms': mean_onnx_cpu,
            'std_ms': std_onnx_cpu
        },
        'pytorch_gpu': gpu_metrics
    }

    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(f"\nReporte de benchmark guardado exitosamente en: {out_file}")

if __name__ == '__main__':
    main()
