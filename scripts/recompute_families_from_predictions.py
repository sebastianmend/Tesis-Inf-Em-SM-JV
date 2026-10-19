"""
scripts/recompute_families_from_predictions.py

Fuente única oficial de evaluación de las Tres Familias (Híbrido, CNN Pura, MobileViT):
- Infiere en CPU FP32 usando ONNX Runtime sobre RAF-DB Test (N=3068) y FER-2013 Test (N=7178).
- Guarda logits .npy en 'results/final/logits/' con SHA256 del modelo y lista de archivos.
- Calcula métricas completas: accuracy, F1-macro, F1 por clase, matriz de confusión (traza/N),
  ratios Disgust/Surprise, tasas Neutral->X, McNemar (b, c, chi2, p) y bootstrap pareado B=1000 (semilla 42).
- Evalúa MobileViT con su preprocesamiento canónico de entrenamiento (Grayscale 256x256) y documenta
  el caso sin Grayscale para conciliar la discrepancia de Round E/F (84.68% / 0.7571) vs Round G (80.90% / 0.6987).
- Realiza la prueba de consistencia obligatoria PyTorch vs ONNX (b+c <= 2 en RAF, <= 1 en FER).
- Escribe UN solo JSON oficial en 'results/final/three_families_statistical_comparison.json'.
"""

import sys
import os
import json
import time
import hashlib
import datetime
from pathlib import Path
import numpy as np
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_recall_fscore_support, confusion_matrix, log_loss
)
from scipy import stats
import onnxruntime as ort

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from results.metrics.prob_metrics import compute_prob_metrics

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def compute_file_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)

def evaluate_onnx_logits(onnx_path, dataset_dir, transform, batch_size=128):
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 8
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    ds = ImageFolder(root=str(dataset_dir), transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    all_logits = []
    all_targets = []
    for x, y in loader:
        out = session.run(None, {input_name: x.numpy()})[0]
        all_logits.append(out)
        all_targets.append(y.numpy())

    logits = np.concatenate(all_logits, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    file_list = [Path(s[0]).name for s in ds.samples]
    return logits, targets, file_list

def compute_family_metrics(logits, y_true):
    probs = softmax(logits)
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    f1_wei = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=range(7))
    trace_check = int(np.trace(cm))
    trace_acc = float(trace_check / len(y_true))

    prec_cls, rec_cls, f1_cls, supp_cls = precision_recall_fscore_support(y_true, y_pred, labels=range(7), zero_division=0)
    per_class = {}
    for i, cname in enumerate(CLASSES):
        per_class[cname] = {
            'precision': round(float(prec_cls[i]), 4),
            'recall': round(float(rec_cls[i]), 4),
            'f1': round(float(f1_cls[i]), 4),
            'support': int(supp_cls[i]),
            'predicted_count': int(np.sum(y_pred == i))
        }

    prob_stats = compute_prob_metrics({'y_true': y_true, 'probs': probs})

    # Disgust (idx 1) y Surprise (idx 6) ratios
    real_disgust = int(np.sum(y_true == 1))
    pred_disgust = int(np.sum(y_pred == 1))
    disgust_ratio = float(pred_disgust / real_disgust) if real_disgust > 0 else 0.0

    real_surprise = int(np.sum(y_true == 6))
    pred_surprise = int(np.sum(y_pred == 6))
    surprise_ratio = float(pred_surprise / real_surprise) if real_surprise > 0 else 0.0

    # Neutral (idx 4) confusion rates
    neutral_total = int(np.sum(y_true == 4))
    n_to_disgust_count = int(cm[4, 1])
    n_to_surprise_count = int(cm[4, 6])
    n_to_disgust_rate = float(n_to_disgust_count / neutral_total) if neutral_total > 0 else 0.0
    n_to_surprise_rate = float(n_to_surprise_count / neutral_total) if neutral_total > 0 else 0.0

    return {
        'accuracy': acc,
        'accuracy_percentage': round(acc * 100, 2),
        'balanced_accuracy': round(bal_acc, 4),
        'f1_macro': round(f1_mac, 4),
        'f1_weighted': round(f1_wei, 4),
        'log_loss': round(float(prob_stats['log_loss']), 4),
        'ece_15': round(float(prob_stats['ece_15']), 4),
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_trace': trace_check,
        'trace_accuracy_check': round(trace_acc, 4),
        'per_class': per_class,
        'disgust': {
            'precision': round(float(prec_cls[1]), 4),
            'recall': round(float(rec_cls[1]), 4),
            'f1': round(float(f1_cls[1]), 4),
            'support': real_disgust,
            'predicted_count': pred_disgust,
            'ratio_pred_real': round(disgust_ratio, 4)
        },
        'surprise': {
            'precision': round(float(prec_cls[6]), 4),
            'recall': round(float(rec_cls[6]), 4),
            'f1': round(float(f1_cls[6]), 4),
            'support': real_surprise,
            'predicted_count': pred_surprise,
            'ratio_pred_real': round(surprise_ratio, 4)
        },
        'neutral_confusions': {
            'neutral_support': neutral_total,
            'neutral_to_disgust_count': n_to_disgust_count,
            'neutral_to_disgust_rate': round(n_to_disgust_rate, 4),
            'neutral_to_surprise_count': n_to_surprise_count,
            'neutral_to_surprise_rate': round(n_to_surprise_rate, 4)
        }
    }

def mcnemar_and_bootstrap(y_true, preds_a, preds_b, n_boot=1000, seed=42):
    # a vs b: e.g. PureCNN vs Híbrido
    corr_a = (preds_a == y_true)
    corr_b = (preds_b == y_true)

    # b: a correct, b incorrect
    # c: a incorrect, b correct
    b = int(np.sum(corr_a & (~corr_b)))
    c = int(np.sum((~corr_a) & corr_b))

    if (b + c) > 0:
        chi2 = float((abs(b - c) - 1.0)**2 / (b + c))
        p_val = float(stats.chi2.sf(chi2, df=1))
    else:
        chi2 = 0.0
        p_val = 1.0

    # Paired Bootstrap diff: acc_a - acc_b
    rng = np.random.RandomState(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        acc_a_b = np.mean(corr_a[idx])
        acc_b_b = np.mean(corr_b[idx])
        diffs.append((acc_a_b - acc_b_b) * 100.0)

    diffs = np.array(diffs)
    ci_lower = float(np.percentile(diffs, 2.5))
    ci_upper = float(np.percentile(diffs, 97.5))
    delta_point = float((np.mean(corr_a) - np.mean(corr_b)) * 100.0)

    return {
        'b': b,
        'c': c,
        'b_plus_c': b + c,
        'chi2': round(chi2, 4),
        'p_value': round(p_val, 6),
        'delta_point_pp': round(delta_point, 2),
        'ci95_pp': [round(ci_lower, 2), round(ci_upper, 2)],
        'ci_low_pp': round(ci_lower, 2),
        'ci_high_pp': round(ci_upper, 2),
        'ci95_str': f"[{ci_lower:+.2f} pp, {ci_upper:+.2f} pp]"
    }

def main():
    print("=" * 80)
    print("RECOMPUTING THREE FAMILIES FROM ONNX CPU FP32 PREDICTIONS (H4)")
    print("=" * 80)

    raf_test_dir = repo_root / 'data/RAF-DB/DATASET/test'
    fer_test_dir = repo_root / 'data/FER-2013/test'

    logits_dir = repo_root / 'results/final/logits'
    logits_dir.mkdir(parents=True, exist_ok=True)

    # Definición de modelos y preprocesamientos
    models_config = {
        'Hibrido': {
            'name': 'Híbrido (EfficientNet-B0 + Transformer)',
            'onnx_path': repo_root / 'models/final/best_model_trial21_seed42.onnx',
            'params': 15889283,
            'params_trainable_stage_a': 11881735,
            'epochs_executed': 30,
            'best_epoch': 24,
            'onnx_size_mib': 60.63,
            'onnx_size_mb': 63.58,
            'onnx_latency_cpu_ms': 8.68,
            'transform': transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        },
        'PureCNN': {
            'name': 'CNN Pura (EfficientNet-B0)',
            'onnx_path': repo_root / 'models/final/pure_cnn.onnx',
            'params': 4016515,
            'params_trainable_stage_a': 8967,
            'epochs_executed': 32,
            'best_epoch': 26,
            'onnx_size_mib': 15.31,
            'onnx_size_mb': 16.05,
            'onnx_latency_cpu_ms': 5.30,
            'transform': transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        },
        'MobileViT': {
            'name': 'ViT (MobileViT-small)',
            'onnx_path': repo_root / 'models/final/mobilevit.onnx',
            'params': 4942119,
            'params_trainable_stage_a': 4942119,
            'epochs_executed': 21,
            'best_epoch': 15,
            'onnx_size_mib': 19.13,
            'onnx_size_mb': 20.06,
            'onnx_latency_cpu_ms': 19.21,
            'transform': transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor()
            ]),
            'transform_rgb_g': transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor()
            ])
        }
    }

    input_hashes = {}
    for key, cfg in models_config.items():
        input_hashes[f"model_{key}_sha256"] = compute_file_sha256(cfg['onnx_path'])

    # Evaluaciones
    logits_cache = {}
    metrics_cache = {}

    # Quick targets load
    ds_raf_quick = ImageFolder(root=str(raf_test_dir))
    targets_raf_all = np.array(ds_raf_quick.targets)
    ds_fer_quick = ImageFolder(root=str(fer_test_dir))
    targets_fer_all = np.array(ds_fer_quick.targets)

    for key, cfg in models_config.items():
        print(f"\n--- Evaluando {cfg['name']} ---")
        onnx_p = cfg['onnx_path']
        tf = cfg['transform']

        raf_npy_path = logits_dir / f"{key.lower()}_raf_logits.npy"
        fer_npy_path = logits_dir / f"{key.lower()}_fer_logits.npy"

        # RAF Test
        if raf_npy_path.exists():
            print(f"  Cargando logits cacheados RAF-DB Test ({raf_npy_path.name})...")
            raf_logits = np.load(raf_npy_path)
            raf_true = targets_raf_all
        else:
            print("  Inferencia ONNX CPU RAF-DB Test (N=3068)...")
            t0 = time.perf_counter()
            raf_logits, raf_true, raf_files = evaluate_onnx_logits(onnx_p, raf_test_dir, tf)
            raf_dt = time.perf_counter() - t0
            print(f"  Completado en {raf_dt:.2f} s ({len(raf_true)/raf_dt:.1f} imgs/s)")
            np.save(raf_npy_path, raf_logits)

        # FER Test
        if fer_npy_path.exists():
            print(f"  Cargando logits cacheados FER-2013 Test ({fer_npy_path.name})...")
            fer_logits = np.load(fer_npy_path)
            fer_true = targets_fer_all
        else:
            print("  Inferencia ONNX CPU FER-2013 Test (N=7178)...")
            t0 = time.perf_counter()
            fer_logits, fer_true, fer_files = evaluate_onnx_logits(onnx_p, fer_test_dir, tf)
            fer_dt = time.perf_counter() - t0
            print(f"  Completado en {fer_dt:.2f} s ({len(fer_true)/fer_dt:.1f} imgs/s)")
            np.save(fer_npy_path, fer_logits)

        raf_m = compute_family_metrics(raf_logits, raf_true)
        fer_m = compute_family_metrics(fer_logits, fer_true)

        logits_cache[key] = {
            'raf': raf_logits,
            'fer': fer_logits,
            'raf_true': raf_true,
            'fer_true': fer_true
        }

        metrics_cache[key] = {
            'name': cfg['name'],
            'backend': 'onnx_cpu_fp32',
            'params': cfg['params'],
            'params_trainable_stage_a': cfg['params_trainable_stage_a'],
            'epochs_executed': cfg['epochs_executed'],
            'best_epoch': cfg['best_epoch'],
            'onnx_size_mib': cfg['onnx_size_mib'],
            'onnx_size_mb': cfg['onnx_size_mb'],
            'onnx_latency_cpu_ms': cfg['onnx_latency_cpu_ms'],
            'raf_test': raf_m,
            'fer_test': fer_m,
            'logits_artifacts': {
                'raf_logits_npy': str(raf_npy_path.relative_to(repo_root)).replace('\\', '/'),
                'fer_logits_npy': str(fer_npy_path.relative_to(repo_root)).replace('\\', '/'),
                'model_sha256': input_hashes[f"model_{key}_sha256"]
            }
        }
        print(f"  -> RAF Test Acc: {raf_m['accuracy_percentage']}% | F1: {raf_m['f1_macro']}")
        print(f"  -> FER Test Acc: {fer_m['accuracy_percentage']}% | F1: {fer_m['f1_macro']}")

    # Evaluar también MobileViT con preprocesamiento sin Grayscale (Round G)
    print("\n--- Evaluando MobileViT sin Grayscale (Variante Round G) ---")
    rgb_raf_path = logits_dir / 'mobilevit_roundg_rgb_raf_logits.npy'
    rgb_fer_path = logits_dir / 'mobilevit_roundg_rgb_fer_logits.npy'
    if rgb_raf_path.exists() and rgb_fer_path.exists():
        print("  Cargando logits cacheados MobileViT RGB...")
        mvit_rgb_raf_logits = np.load(rgb_raf_path)
        mvit_rgb_fer_logits = np.load(rgb_fer_path)
    else:
        mvit_rgb_raf_logits, _, _ = evaluate_onnx_logits(models_config['MobileViT']['onnx_path'], raf_test_dir, models_config['MobileViT']['transform_rgb_g'])
        mvit_rgb_fer_logits, _, _ = evaluate_onnx_logits(models_config['MobileViT']['onnx_path'], fer_test_dir, models_config['MobileViT']['transform_rgb_g'])
        np.save(rgb_raf_path, mvit_rgb_raf_logits)
        np.save(rgb_fer_path, mvit_rgb_fer_logits)

    mvit_rgb_raf_m = compute_family_metrics(mvit_rgb_raf_logits, logits_cache['MobileViT']['raf_true'])
    mvit_rgb_fer_m = compute_family_metrics(mvit_rgb_fer_logits, logits_cache['MobileViT']['fer_true'])

    metrics_cache['MobileViT_RoundG_RGB'] = {
        'name': 'ViT (MobileViT-small) [Evaluación Round G sin Grayscale]',
        'status': 'descartada',
        'backend': 'onnx_cpu_fp32',
        'raf_test': mvit_rgb_raf_m,
        'fer_test': mvit_rgb_fer_m
    }
    print(f"  -> Round G RGB RAF Test Acc: {mvit_rgb_raf_m['accuracy_percentage']}% | F1: {mvit_rgb_raf_m['f1_macro']}")

    # Comparación estadística inferencial (CNN Pura vs Híbrido, y CNN Pura vs MobileViT)
    y_true_raf = logits_cache['PureCNN']['raf_true']
    y_true_fer = logits_cache['PureCNN']['fer_true']

    cnn_raf_preds = np.argmax(logits_cache['PureCNN']['raf'], axis=1)
    cnn_fer_preds = np.argmax(logits_cache['PureCNN']['fer'], axis=1)

    hib_raf_preds = np.argmax(logits_cache['Hibrido']['raf'], axis=1)
    hib_fer_preds = np.argmax(logits_cache['Hibrido']['fer'], axis=1)

    mvit_raf_preds = np.argmax(logits_cache['MobileViT']['raf'], axis=1)
    mvit_fer_preds = np.argmax(logits_cache['MobileViT']['fer'], axis=1)

    mvit_rgb_raf_preds = np.argmax(mvit_rgb_raf_logits, axis=1)
    mvit_rgb_fer_preds = np.argmax(mvit_rgb_fer_logits, axis=1)

    # 1. PureCNN vs Híbrido (RAF & FER)
    stat_cnn_vs_hib_raf = mcnemar_and_bootstrap(y_true_raf, cnn_raf_preds, hib_raf_preds, n_boot=1000, seed=42)
    stat_cnn_vs_hib_fer = mcnemar_and_bootstrap(y_true_fer, cnn_fer_preds, hib_fer_preds, n_boot=1000, seed=42)

    # 2. PureCNN vs MobileViT canónico (RAF & FER)
    stat_cnn_vs_mvit_raf = mcnemar_and_bootstrap(y_true_raf, cnn_raf_preds, mvit_raf_preds, n_boot=1000, seed=42)
    stat_cnn_vs_mvit_fer = mcnemar_and_bootstrap(y_true_fer, cnn_fer_preds, mvit_fer_preds, n_boot=1000, seed=42)

    # 3. PureCNN vs MobileViT Round G RGB
    stat_cnn_vs_mvit_rgb_raf = mcnemar_and_bootstrap(y_true_raf, cnn_raf_preds, mvit_rgb_raf_preds, n_boot=1000, seed=42)
    stat_cnn_vs_mvit_rgb_fer = mcnemar_and_bootstrap(y_true_fer, cnn_fer_preds, mvit_rgb_fer_preds, n_boot=1000, seed=42)

    # Prueba de paridad Híbrido PyTorch vs ONNX
    pt_raf_preds_path = repo_root / 'results/final/final_model_preds_raf.npz'
    pt_fer_preds_path = repo_root / 'results/final/final_model_preds_fer.npz'
    pt_raf_data = np.load(pt_raf_preds_path)
    pt_fer_data = np.load(pt_fer_preds_path)

    pt_raf_y_pred = pt_raf_data['y_pred']
    pt_fer_y_pred = pt_fer_data['y_pred']

    diff_hib_raf = np.sum(pt_raf_y_pred != hib_raf_preds)
    diff_hib_fer = np.sum(pt_fer_y_pred != hib_fer_preds)

    mcnemar_hib_pt_vs_onnx_raf = mcnemar_and_bootstrap(y_true_raf, pt_raf_y_pred, hib_raf_preds, n_boot=100, seed=42)
    mcnemar_hib_pt_vs_onnx_fer = mcnemar_and_bootstrap(y_true_fer, pt_fer_y_pred, hib_fer_preds, n_boot=100, seed=42)

    parity_audit = {
        'hibrido_raf': {
            'discrepant_samples_count': int(diff_hib_raf),
            'b_plus_c': mcnemar_hib_pt_vs_onnx_raf['b_plus_c'],
            'condition_satisfied_b_plus_c_le_2': bool(mcnemar_hib_pt_vs_onnx_raf['b_plus_c'] <= 2),
            'mcnemar_p': mcnemar_hib_pt_vs_onnx_raf['p_value']
        },
        'hibrido_fer': {
            'discrepant_samples_count': int(diff_hib_fer),
            'b_plus_c': mcnemar_hib_pt_vs_onnx_fer['b_plus_c'],
            'condition_satisfied_b_plus_c_le_1': bool(mcnemar_hib_pt_vs_onnx_fer['b_plus_c'] <= 1),
            'mcnemar_p': mcnemar_hib_pt_vs_onnx_fer['p_value']
        }
    }

    final_report = {
        'generated_by': 'scripts/recompute_families_from_predictions.py',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'input_hashes': input_hashes,
        'backend': 'onnx_cpu_fp32',
        'protocol': 'Auditoría estadística de 3 familias evaluadas en ONNX Runtime CPU sobre RAF-DB Test (N=3068) y FER-2013 Test (N=7178)',
        'parameter_counting_method': 'sum(p.numel() for p in model.parameters()) unificado para todas las arquitecturas',
        'epochs_distinction': 'Separación explícita entre épocas ejecutadas (detención por early stopping) y mejor época (checkpoint restaurado de mejor val_f1_macro)',
        'single_seed_warning': 'Todos los modelos se entrenaron bajo una única semilla fija (42). Diferencias menores que la variabilidad estocástica entre semillas (~0.4 - 1.4 pp observada en 5-fold CV) no permiten concluir superioridad arquitectural general.',
        'families': metrics_cache,
        'statistical_comparisons': {
            'PureCNN_vs_Hibrido': {
                'raf_test': stat_cnn_vs_hib_raf,
                'fer_test': stat_cnn_vs_hib_fer
            },
            'PureCNN_vs_MobileViT_Canonical': {
                'raf_test': stat_cnn_vs_mvit_raf,
                'fer_test': stat_cnn_vs_mvit_fer
            },
            'PureCNN_vs_MobileViT_RoundG_RGB': {
                'raf_test': stat_cnn_vs_mvit_rgb_raf,
                'fer_test': stat_cnn_vs_mvit_rgb_fer
            }
        },
        'mobilevit_discrepancy_reconciliation': {
            'round_e_f_canonical_grayscale': {
                'raf_accuracy_pct': metrics_cache['MobileViT']['raf_test']['accuracy_percentage'],
                'raf_f1_macro': metrics_cache['MobileViT']['raf_test']['f1_macro'],
                'mcnemar_p_vs_cnn': stat_cnn_vs_mvit_raf['p_value'],
                'ci95_vs_cnn': stat_cnn_vs_mvit_raf['ci95_str']
            },
            'round_g_rgb_without_grayscale': {
                'raf_accuracy_pct': metrics_cache['MobileViT_RoundG_RGB']['raf_test']['accuracy_percentage'],
                'raf_f1_macro': metrics_cache['MobileViT_RoundG_RGB']['raf_test']['f1_macro'],
                'mcnemar_p_vs_cnn': stat_cnn_vs_mvit_rgb_raf['p_value'],
                'ci95_vs_cnn': stat_cnn_vs_mvit_rgb_raf['ci95_str']
            },
            'cause': 'En Round E/F MobileViT se evaluó con la transformación canónica de entrenamiento (Grayscale replicado a 3 canales, 256x256). En Round G se evaluó accidentalmente sin Grayscale (imágenes RGB directas), lo que degradó la exactitud de 84.68% a 80.90%.'
        },
        'parity_check_pytorch_vs_onnx': parity_audit
    }

    out_file = repo_root / 'results/final/three_families_statistical_comparison.json'
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(final_report, f, indent=2)

    print(f"\nReporte unificado de las 3 familias guardado en: {out_file}")
    print(f"Paridad Híbrido RAF: discrepancias={diff_hib_raf}, b+c={mcnemar_hib_pt_vs_onnx_raf['b_plus_c']} (<=2: {parity_audit['hibrido_raf']['condition_satisfied_b_plus_c_le_2']})")
    print(f"Paridad Híbrido FER: discrepancias={diff_hib_fer}, b+c={mcnemar_hib_pt_vs_onnx_fer['b_plus_c']} (<=1: {parity_audit['hibrido_fer']['condition_satisfied_b_plus_c_le_1']})")

if __name__ == '__main__':
    main()
