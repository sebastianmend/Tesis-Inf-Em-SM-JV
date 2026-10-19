"""
scripts/generate_backend_table.py

Evalúa y mide empíricamente el modelo final sobre RAF-DB Test y FER-2013 Test
a través de 4 configuraciones de backend:
1. PyTorch GPU TF32 (torch.backends.cuda.matmul.allow_tf32=True, cudnn.allow_tf32=True)
2. PyTorch GPU FP32 (allow_tf32=False)
3. PyTorch CPU FP32 (device='cpu')
4. ONNX Runtime CPU FP32 (CPUExecutionProvider)

Registra:
- backend derivado en tiempo de ejecución
- total de aciertos / total de muestras
- exactitud porcentual
- recall Disgust, recall Surprise, número de predichos Disgust y Surprise
- max diff en logits contra PyTorch GPU TF32 y contra ONNX CPU FP32
- verificación de reproducción de 2584/3068 y 2582/3068

Guarda en results/final/backend_table.json cumpliendo R13.
"""

import os
import sys
import json
import hashlib
import datetime
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_cross_validation import HybridFERModelV2

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def get_metrics(preds, targets):
    n_correct = int(np.sum(preds == targets))
    total = len(targets)
    acc = n_correct / total
    
    # Disgust (1)
    dis_real = int(np.sum(targets == 1))
    dis_pred = int(np.sum(preds == 1))
    dis_tp = int(np.sum((targets == 1) & (preds == 1)))
    dis_rec = (dis_tp / dis_real) if dis_real > 0 else 0.0
    dis_ratio = (dis_pred / dis_real) if dis_real > 0 else 0.0
    
    # Surprise (6)
    sur_real = int(np.sum(targets == 6))
    sur_pred = int(np.sum(preds == 6))
    sur_tp = int(np.sum((targets == 6) & (preds == 6)))
    sur_rec = (sur_tp / sur_real) if sur_real > 0 else 0.0
    sur_ratio = (sur_pred / sur_real) if sur_real > 0 else 0.0
    
    return {
        'n_correct': n_correct,
        'total': total,
        'accuracy': round(acc, 6),
        'accuracy_pct': round(acc * 100.0, 4),
        'disgust_real': dis_real,
        'disgust_pred': dis_pred,
        'disgust_tp': dis_tp,
        'disgust_recall': round(dis_rec, 4),
        'disgust_ratio': round(dis_ratio, 4),
        'surprise_real': sur_real,
        'surprise_pred': sur_pred,
        'surprise_tp': sur_tp,
        'surprise_recall': round(sur_rec, 4),
        'surprise_ratio': round(sur_ratio, 4)
    }

def main():
    pth_path = REPO_ROOT / 'models/final/best_model_trial21_seed42.pth'
    onnx_path = REPO_ROOT / 'models/final/best_model_trial21_seed42.onnx'
    
    raf_test_dir = REPO_ROOT / 'data/RAF-DB/DATASET/test'
    fer_test_dir = REPO_ROOT / 'data/FER-2013/test'
    
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    raf_ds = ImageFolder(root=str(raf_test_dir), transform=tf)
    fer_ds = ImageFolder(root=str(fer_test_dir), transform=tf)
    
    raf_targets = np.array(raf_ds.targets)
    fer_targets = np.array(fer_ds.targets)
    
    # Precache tensor batches in RAM to ensure exact reproducible inputs across runs
    raf_loader = DataLoader(raf_ds, batch_size=128, shuffle=False, num_workers=2)
    fer_loader = DataLoader(fer_ds, batch_size=128, shuffle=False, num_workers=2)
    
    print("Precargando tensores de evaluación en RAM...")
    raf_batches = [b[0] for b in raf_loader]
    fer_batches = [b[0] for b in fer_loader]
    
    results = {
        'generated_by': 'scripts/generate_backend_table.py',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'input_hashes': {
            'models/final/best_model_trial21_seed42.pth': compute_sha256(pth_path),
            'models/final/best_model_trial21_seed42.onnx': compute_sha256(onnx_path)
        },
        'backends': {}
    }
    
    # 1. PyTorch GPU TF32
    print("\n--- Evaluando PyTorch GPU TF32 ---")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    b_tf32 = f"pytorch_gpu_tf32_{torch.cuda.get_device_name(0).replace(' ', '_')}" if torch.cuda.is_available() else "cpu"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = HybridFERModelV2(num_classes=7, dropout_p=0.355132).to(device)
    model.load_state_dict(torch.load(pth_path, map_location=device, weights_only=True))
    model.eval()
    
    logits_raf_tf32 = []
    with torch.no_grad():
        for bx in raf_batches:
            out = model(bx.to(device))
            logits_raf_tf32.append(out.cpu().numpy())
    logits_raf_tf32 = np.concatenate(logits_raf_tf32, axis=0)
    
    logits_fer_tf32 = []
    with torch.no_grad():
        for bx in fer_batches:
            out = model(bx.to(device))
            logits_fer_tf32.append(out.cpu().numpy())
    logits_fer_tf32 = np.concatenate(logits_fer_tf32, axis=0)
    
    preds_raf_tf32 = np.argmax(logits_raf_tf32, axis=1)
    preds_fer_tf32 = np.argmax(logits_fer_tf32, axis=1)
    
    results['backends']['pytorch_gpu_tf32'] = {
        'backend': 'pytorch_gpu_tf32',
        'device': str(device),
        'hardware': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'raf_test': get_metrics(preds_raf_tf32, raf_targets),
        'fer_test': get_metrics(preds_fer_tf32, fer_targets)
    }
    print(f"RAF TF32: {results['backends']['pytorch_gpu_tf32']['raf_test']['n_correct']}/{len(raf_targets)} ({results['backends']['pytorch_gpu_tf32']['raf_test']['accuracy_pct']}%)")
    print(f"FER TF32: {results['backends']['pytorch_gpu_tf32']['fer_test']['n_correct']}/{len(fer_targets)} ({results['backends']['pytorch_gpu_tf32']['fer_test']['accuracy_pct']}%)")
    
    # 2. PyTorch GPU FP32 (TF32 Off)
    print("\n--- Evaluando PyTorch GPU FP32 (TF32 Off) ---")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    
    logits_raf_fp32 = []
    with torch.no_grad():
        for bx in raf_batches:
            out = model(bx.to(device))
            logits_raf_fp32.append(out.cpu().numpy())
    logits_raf_fp32 = np.concatenate(logits_raf_fp32, axis=0)
    
    logits_fer_fp32 = []
    with torch.no_grad():
        for bx in fer_batches:
            out = model(bx.to(device))
            logits_fer_fp32.append(out.cpu().numpy())
    logits_fer_fp32 = np.concatenate(logits_fer_fp32, axis=0)
    
    preds_raf_fp32 = np.argmax(logits_raf_fp32, axis=1)
    preds_fer_fp32 = np.argmax(logits_fer_fp32, axis=1)
    
    results['backends']['pytorch_gpu_fp32'] = {
        'backend': 'pytorch_gpu_fp32',
        'device': str(device),
        'hardware': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'raf_test': get_metrics(preds_raf_fp32, raf_targets),
        'fer_test': get_metrics(preds_fer_fp32, fer_targets)
    }
    print(f"RAF FP32 GPU: {results['backends']['pytorch_gpu_fp32']['raf_test']['n_correct']}/{len(raf_targets)} ({results['backends']['pytorch_gpu_fp32']['raf_test']['accuracy_pct']}%)")
    print(f"FER FP32 GPU: {results['backends']['pytorch_gpu_fp32']['fer_test']['n_correct']}/{len(fer_targets)} ({results['backends']['pytorch_gpu_fp32']['fer_test']['accuracy_pct']}%)")
    
    # 3. PyTorch CPU FP32
    print("\n--- Evaluando PyTorch CPU FP32 ---")
    model_cpu = HybridFERModelV2(num_classes=7, dropout_p=0.355132).to('cpu')
    model_cpu.load_state_dict(torch.load(pth_path, map_location='cpu', weights_only=True))
    model_cpu.eval()
    
    logits_raf_cpu = []
    with torch.no_grad():
        for bx in raf_batches:
            out = model_cpu(bx)
            logits_raf_cpu.append(out.numpy())
    logits_raf_cpu = np.concatenate(logits_raf_cpu, axis=0)
    
    logits_fer_cpu = []
    with torch.no_grad():
        for bx in fer_batches:
            out = model_cpu(bx)
            logits_fer_cpu.append(out.numpy())
    logits_fer_cpu = np.concatenate(logits_fer_cpu, axis=0)
    
    preds_raf_cpu = np.argmax(logits_raf_cpu, axis=1)
    preds_fer_cpu = np.argmax(logits_fer_cpu, axis=1)
    
    results['backends']['pytorch_cpu_fp32'] = {
        'backend': 'pytorch_cpu_fp32',
        'device': 'cpu',
        'hardware': 'x86_64 CPU',
        'raf_test': get_metrics(preds_raf_cpu, raf_targets),
        'fer_test': get_metrics(preds_fer_cpu, fer_targets)
    }
    print(f"RAF CPU: {results['backends']['pytorch_cpu_fp32']['raf_test']['n_correct']}/{len(raf_targets)} ({results['backends']['pytorch_cpu_fp32']['raf_test']['accuracy_pct']}%)")
    print(f"FER CPU: {results['backends']['pytorch_cpu_fp32']['fer_test']['n_correct']}/{len(fer_targets)} ({results['backends']['pytorch_cpu_fp32']['fer_test']['accuracy_pct']}%)")
    
    # 4. ONNX Runtime CPU FP32
    print("\n--- Evaluando ONNX Runtime CPU FP32 ---")
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 8
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    
    logits_raf_ort = []
    for bx in raf_batches:
        out = session.run(None, {input_name: bx.numpy()})[0]
        logits_raf_ort.append(out)
    logits_raf_ort = np.concatenate(logits_raf_ort, axis=0)
    
    logits_fer_ort = []
    for bx in fer_batches:
        out = session.run(None, {input_name: bx.numpy()})[0]
        logits_fer_ort.append(out)
    logits_fer_ort = np.concatenate(logits_fer_ort, axis=0)
    
    preds_raf_ort = np.argmax(logits_raf_ort, axis=1)
    preds_fer_ort = np.argmax(logits_fer_ort, axis=1)
    
    results['backends']['onnx_cpu_fp32'] = {
        'backend': 'onnx_cpu_fp32',
        'providers': session.get_providers(),
        'hardware': 'x86_64 CPU (ONNX Runtime)',
        'raf_test': get_metrics(preds_raf_ort, raf_targets),
        'fer_test': get_metrics(preds_fer_ort, fer_targets)
    }
    print(f"RAF ONNX: {results['backends']['onnx_cpu_fp32']['raf_test']['n_correct']}/{len(raf_targets)} ({results['backends']['onnx_cpu_fp32']['raf_test']['accuracy_pct']}%)")
    print(f"FER ONNX: {results['backends']['onnx_cpu_fp32']['fer_test']['n_correct']}/{len(fer_targets)} ({results['backends']['onnx_cpu_fp32']['fer_test']['accuracy_pct']}%)")
    
    # Validaciones cruzadas y cálculo de max diff
    diff_gpu_tf32_vs_ort_raf = float(np.max(np.abs(logits_raf_tf32 - logits_raf_ort)))
    diff_cpu_fp32_vs_ort_raf = float(np.max(np.abs(logits_raf_cpu - logits_raf_ort)))
    diff_gpu_fp32_vs_ort_raf = float(np.max(np.abs(logits_raf_fp32 - logits_raf_ort)))
    
    results['comparisons'] = {
        'raf_max_diff_pytorch_gpu_tf32_vs_onnx_cpu': diff_gpu_tf32_vs_ort_raf,
        'raf_max_diff_pytorch_gpu_fp32_vs_onnx_cpu': diff_gpu_fp32_vs_ort_raf,
        'raf_max_diff_pytorch_cpu_fp32_vs_onnx_cpu': diff_cpu_fp32_vs_ort_raf,
        'target_2584_reproduced_by': [b for b, v in results['backends'].items() if v['raf_test']['n_correct'] == 2584],
        'target_2582_reproduced_by': [b for b, v in results['backends'].items() if v['raf_test']['n_correct'] == 2582]
    }
    
    out_json = REPO_ROOT / 'results/final/backend_table.json'
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"\nTabla de backends guardada exitosamente en: {out_json}")
    print(f"Reproducción de 2584/3068 (84.22%): {results['comparisons']['target_2584_reproduced_by']}")
    print(f"Reproducción de 2582/3068 (84.16%): {results['comparisons']['target_2582_reproduced_by']}")
    print(f"Diff PyTorch CPU vs ONNX CPU: {diff_cpu_fp32_vs_ort_raf:.6e}")
    print(f"Diff PyTorch GPU TF32 vs ONNX CPU: {diff_gpu_tf32_vs_ort_raf:.6e}")

if __name__ == '__main__':
    main()
