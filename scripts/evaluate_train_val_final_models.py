"""
scripts/evaluate_train_val_final_models.py

Evaluación estricta de particiones Train y Val (y verificación de Test-RAF y Test-FER)
para el modelo final Trial 21 (ONNX CPU FP32), Pure CNN y MobileViT.
Cumple Reglas R1-R13:
- Split canónico RAF-DB Train 80% / Val 20% con semilla 42.
- Modo eval, sin data augmentation.
- Solo lectura de modelos ya exportados en models/final/.
- Trazabilidad R13 (generated_by, generated_at, input_hashes).
"""

import sys
import os
import time
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef, cohen_kappa_score,
    confusion_matrix
)
import onnxruntime as ort

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from results.metrics.prob_metrics import compute_prob_metrics

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def get_file_sha256(filepath):
    p = Path(filepath)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def benchmark_single_latency_ms(session, input_name, img_shape=(3, 224, 224), n_warmup=15, n_iter=100):
    dummy = np.random.randn(1, *img_shape).astype(np.float32)
    for _ in range(n_warmup):
        _ = session.run(None, {input_name: dummy})
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: dummy})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))

def run_onnx_inference(session, input_name, dataloader):
    all_preds = []
    all_probs = []
    all_targets = []
    for x, y in dataloader:
        x_np = x.numpy()
        logits = session.run(None, {input_name: x_np})[0]
        # Softmax
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        preds = np.argmax(probs, axis=1)
        all_preds.extend(preds)
        all_probs.extend(probs)
        all_targets.extend(y.numpy())
    return np.array(all_targets), np.array(all_preds), np.array(all_probs)

def compute_all_metrics(y_true, y_pred, probs, latency_ms=None):
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    prec_weighted = float(precision_score(y_true, y_pred, average='weighted', zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average='macro', zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, average='weighted', zero_division=0))
    f1_m = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    
    prob_m = compute_prob_metrics({'y_true': y_true, 'probs': probs})
    
    per_class = {}
    for i, c_name in enumerate(CLASSES):
        mask_true = (y_true == i)
        mask_pred = (y_pred == i)
        support = int(np.sum(mask_true))
        c_prec = float(precision_score(y_true == i, y_pred == i, zero_division=0))
        c_rec = float(recall_score(y_true == i, y_pred == i, zero_division=0))
        c_f1 = float(f1_score(y_true == i, y_pred == i, zero_division=0))
        per_class[c_name] = {
            'precision': c_prec,
            'recall': c_rec,
            'f1': c_f1,
            'support': support
        }
        
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES))).tolist()
    
    res = {
        'accuracy': acc,
        'accuracy_percentage': round(acc * 100.0, 2),
        'balanced_accuracy': bal_acc,
        'balanced_accuracy_percentage': round(bal_acc * 100.0, 2),
        'precision_macro': prec_macro,
        'precision_weighted': prec_weighted,
        'recall_macro': rec_macro,
        'recall_weighted': rec_weighted,
        'f1_macro': f1_m,
        'f1_weighted': f1_w,
        'mcc': mcc,
        'kappa': kappa,
        'roc_auc_macro': prob_m['roc_auc_macro'],
        'log_loss': prob_m['log_loss'],
        'ece': prob_m['ece_15'],
        'brier_score': prob_m['brier_score'],
        'latency_cpu_ms': latency_ms,
        'per_class': per_class,
        'confusion_matrix': cm
    }
    return res

def main():
    print("================================================================================")
    print("EVALUACIÓN SISTEMÁTICA TRAIN / VAL / TEST PARA MODELOS FINALES (ONNX CPU FP32)")
    print("================================================================================")

    # 1. Definición de splits canónicos (Semilla 42)
    raf_train_dir = repo_root / 'data/RAF-DB/DATASET/train'
    raw_ds = ImageFolder(str(raf_train_dir))
    n_total = len(raw_ds)
    gen = torch.Generator().manual_seed(42)
    train_subset, val_subset = torch.utils.data.random_split(raw_ds, [0.8, 0.2], generator=gen)
    train_idx = list(train_subset.indices)
    val_idx = list(val_subset.indices)

    print(f"Split canónico: Train N = {len(train_idx)}, Val N = {len(val_idx)}")

    # Transformaciones estándar de evaluación
    eval_tf_224 = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    eval_tf_256 = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor()
    ])

    # Datasets 224x224
    ds_train_224 = ImageFolder(str(raf_train_dir), transform=eval_tf_224)
    ds_val_224 = ImageFolder(str(raf_train_dir), transform=eval_tf_224)
    ld_train_224 = DataLoader(Subset(ds_train_224, train_idx), batch_size=64, shuffle=False, num_workers=0)
    ld_val_224 = DataLoader(Subset(ds_val_224, val_idx), batch_size=64, shuffle=False, num_workers=0)

    raf_test_224 = ImageFolder(str(repo_root / 'data/RAF-DB/DATASET/test'), transform=eval_tf_224)
    ld_raf_224 = DataLoader(raf_test_224, batch_size=64, shuffle=False, num_workers=0)

    fer_test_224 = ImageFolder(str(repo_root / 'data/FER-2013/test'), transform=eval_tf_224)
    ld_fer_224 = DataLoader(fer_test_224, batch_size=64, shuffle=False, num_workers=0)

    # Datasets 256x256 (MobileViT)
    ds_train_256 = ImageFolder(str(raf_train_dir), transform=eval_tf_256)
    ds_val_256 = ImageFolder(str(raf_train_dir), transform=eval_tf_256)
    ld_train_256 = DataLoader(Subset(ds_train_256, train_idx), batch_size=64, shuffle=False, num_workers=0)
    ld_val_256 = DataLoader(Subset(ds_val_256, val_idx), batch_size=64, shuffle=False, num_workers=0)

    raf_test_256 = ImageFolder(str(repo_root / 'data/RAF-DB/DATASET/test'), transform=eval_tf_256)
    ld_raf_256 = DataLoader(raf_test_256, batch_size=64, shuffle=False, num_workers=0)

    fer_test_256 = ImageFolder(str(repo_root / 'data/FER-2013/test'), transform=eval_tf_256)
    ld_fer_256 = DataLoader(fer_test_256, batch_size=64, shuffle=False, num_workers=0)

    # Modelos ONNX a evaluar
    models_info = {
        'trial21': {
            'path': repo_root / 'models/final/best_model_trial21_seed42.onnx',
            'shape': (3, 224, 224),
            'loaders': {
                'Train': ld_train_224,
                'Val': ld_val_224,
                'Test-RAF': ld_raf_224,
                'Test-FER': ld_fer_224
            }
        },
        'pure_cnn': {
            'path': repo_root / 'models/final/pure_cnn.onnx',
            'shape': (3, 224, 224),
            'loaders': {
                'Train': ld_train_224,
                'Val': ld_val_224,
                'Test-RAF': ld_raf_224,
                'Test-FER': ld_fer_224
            }
        },
        'mobilevit': {
            'path': repo_root / 'models/final/mobilevit.onnx',
            'shape': (3, 256, 256),
            'loaders': {
                'Train': ld_train_256,
                'Val': ld_val_256,
                'Test-RAF': ld_raf_256,
                'Test-FER': ld_fer_256
            }
        }
    }

    results = {}
    input_hashes = {}

    for m_key, m_cfg in models_info.items():
        m_path = m_cfg['path']
        rel_m_path = m_path.relative_to(repo_root).as_posix()
        sha = get_file_sha256(m_path)
        input_hashes[rel_m_path] = sha
        print(f"\n--- Evaluando {m_key} ({rel_m_path}, SHA: {sha[:12]}...) ---")

        sess = ort.InferenceSession(str(m_path), providers=['CPUExecutionProvider'])
        inp_name = sess.get_inputs()[0].name
        lat_ms = benchmark_single_latency_ms(sess, inp_name, m_cfg['shape'])
        print(f"Latencia CPU monohilo (mediana batch=1): {lat_ms:.2f} ms")

        results[m_key] = {
            'model_file': rel_m_path,
            'backend': 'onnx_cpu_fp32',
            'latency_median_cpu_ms': round(lat_ms, 2),
            'partitions': {}
        }

        for part_name, ld in m_cfg['loaders'].items():
            t0 = time.perf_counter()
            y_t, y_p, p_arr = run_onnx_inference(sess, inp_name, ld)
            elap = time.perf_counter() - t0
            metrics = compute_all_metrics(y_t, y_p, p_arr, latency_ms=round(lat_ms, 2))
            results[m_key]['partitions'][part_name] = metrics
            print(f"  {part_name:<10}: Acc = {metrics['accuracy_percentage']:.2f}% | F1-Macro = {metrics['f1_macro']:.4f} | Log-Loss = {metrics['log_loss']:.4f} | ECE = {metrics['ece']:.4f} [{elap:.1f}s]")

    # Estructurar metadatos R13
    output_data = {
        'generated_by': 'scripts/evaluate_train_val_final_models.py',
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'input_hashes': input_hashes,
        'description': 'Métricas completas evaluadas bajo backend ONNX CPU FP32 sin augmentation sobre split canónico (seed 42) y particiones de test.',
        'models': results
    }

    out_file = repo_root / 'results/final/model_evaluation_train_val.json'
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n[ÉXITO] Archivo de resultados guardado con metadatos R13 en: {out_file}")

if __name__ == '__main__':
    main()
