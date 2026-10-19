"""
results/metrics/prob_metrics.py

Módulo canónico y fuente única de verdad para el cálculo de métricas probabilísticas:
- Log-Loss (entropía cruzada multiclase)
- ROC-AUC Macro (One-vs-Rest)
- PR-AUC Macro (Average Precision)
- ECE (Expected Calibration Error con 15 bins uniformes)
- Brier Score multiclase (media de suma de errores cuadráticos)

Regla R1: Todas las métricas probabilísticas de los reportes provienen de este archivo
y de la tabla maestra 'results/tables/prob_metrics_master.csv'.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import log_loss, roc_auc_score, average_precision_score
from sklearn.preprocessing import label_binarize

def compute_prob_metrics(npz_input, num_classes=7, n_bins=15):
    """
    Calcula métricas probabilísticas estandarizadas a partir de un archivo NPZ o diccionario.
    Requiere 'y_true' y 'probs' (o 'logits'). Si contiene 'logits', aplica softmax estándar (T=1.0).
    """
    if isinstance(npz_input, (str, Path)):
        data = np.load(npz_input)
    else:
        data = npz_input

    y_true = np.array(data['y_true'])
    if 'probs' in data:
        probs = np.array(data['probs'])
    elif 'logits' in data:
        logits = np.array(data['logits'])
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    else:
        raise ValueError("El archivo NPZ debe contener 'probs' o 'logits'")

    # Asegurar tipo flotante y clip para estabilidad numérica idéntica a Scikit-Learn
    probs = np.clip(probs.astype(np.float64), 1e-15, 1.0 - 1e-15)
    probs = probs / np.sum(probs, axis=1, keepdims=True)

    y_bin = label_binarize(y_true, classes=range(num_classes))
    ll = float(log_loss(y_true, probs, labels=range(num_classes)))
    roc_auc = float(roc_auc_score(y_bin, probs, average='macro', multi_class='ovr'))
    pr_auc = float(average_precision_score(y_bin, probs, average='macro'))
    
    # Brier Score multiclase: E[sum_k (p_k - y_k)^2]
    brier = float(np.mean(np.sum((probs - y_bin) ** 2, axis=1)))

    # ECE (Expected Calibration Error) con n_bins uniformes
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        bin_lower, bin_upper = bins[i], bins[i + 1]
        if i == n_bins - 1:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences >= bin_lower) & (confidences < bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(acc_in_bin - conf_in_bin) * prop_in_bin

    return {
        'log_loss': ll,
        'roc_auc_macro': roc_auc,
        'pr_auc_macro': pr_auc,
        'ece_15': float(ece),
        'brier_score': brier
    }

def generate_prob_metrics_master_table():
    """
    Genera la tabla maestra results/tables/prob_metrics_master.csv procesando todos
    los archivos de predicción NPZ de:
    - Campeón Histórico (V2 Baseline)
    - Campeón (5-Fold CV)
    - Trial 21 (5-Fold CV)
    - Modelo Final PyTorch (Seed 42)
    - Modelo Final ONNX CPU (Seed 42)
    sobre RAF-DB Test (In-Domain) y FER-2013 Test (Cross-Domain).
    """
    repo_root = Path(__file__).resolve().parent.parent.parent
    tables_dir = repo_root / 'results' / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_csv = tables_dir / 'prob_metrics_master.csv'

    rows = []

    # 1. Campeón Histórico
    models_single = [
        ('campeon_historico', 'Campeón Histórico (V2 Baseline)', 'RAF-DB Test (In-Domain)', 'results/preds/V2_Test-RAF.npz'),
        ('campeon_historico', 'Campeón Histórico (V2 Baseline)', 'FER-2013 Test (Cross-Domain)', 'results/preds/V2_Test-FER.npz'),
        ('final_model_pytorch', 'Modelo Final (PyTorch Seed 42)', 'RAF-DB Test (In-Domain)', 'results/final/final_model_preds_raf.npz'),
        ('final_model_pytorch', 'Modelo Final (PyTorch Seed 42)', 'FER-2013 Test (Cross-Domain)', 'results/final/final_model_preds_fer.npz'),
        ('final_model_onnx', 'Modelo Final (ONNX CPU)', 'RAF-DB Test (In-Domain)', 'results/final/final_model_onnx_preds_raf.npz'),
        ('final_model_onnx', 'Modelo Final (ONNX CPU)', 'FER-2013 Test (Cross-Domain)', 'results/final/final_model_onnx_preds_fer.npz'),
    ]

    for model_id, name, dataset, rel_path in models_single:
        p = repo_root / rel_path
        if p.exists():
            m = compute_prob_metrics(p)
            rows.append({
                'model_id': model_id,
                'model_name': name,
                'backend': 'onnx_cpu_fp32' if 'onnx' in model_id else 'pytorch_gpu_tf32',
                'dataset': dataset,
                'eval_type': 'single_model',
                'log_loss': m['log_loss'],
                'log_loss_std': 0.0,
                'roc_auc_macro': m['roc_auc_macro'],
                'roc_auc_macro_std': 0.0,
                'pr_auc_macro': m['pr_auc_macro'],
                'pr_auc_macro_std': 0.0,
                'ece_15': m['ece_15'],
                'ece_15_std': 0.0,
                'brier_score': m['brier_score'],
                'brier_score_std': 0.0,
                'source_files': rel_path
            })

    # 2. Modelos CV (5-Folds)
    cv_configs = [
        ('campeon_cv', 'Campeón (5-Fold CV)', 'RAF-DB Test (In-Domain)', 'campeon', 'raf'),
        ('campeon_cv', 'Campeón (5-Fold CV)', 'FER-2013 Test (Cross-Domain)', 'campeon', 'fer'),
        ('trial_21_cv', 'Trial 21 (5-Fold CV)', 'RAF-DB Test (In-Domain)', 'trial_21', 'raf'),
        ('trial_21_cv', 'Trial 21 (5-Fold CV)', 'FER-2013 Test (Cross-Domain)', 'trial_21', 'fer'),
    ]

    for model_id, name, dataset, prefix, ds_tag in cv_configs:
        fold_metrics = []
        files = []
        for k in range(5):
            rel_p = f'results/cv/test_preds/{prefix}_fold{k}_test_{ds_tag}.npz'
            p = repo_root / rel_p
            if p.exists():
                files.append(rel_p)
                fold_metrics.append(compute_prob_metrics(p))

        if len(fold_metrics) == 5:
            ll_vals = [fm['log_loss'] for fm in fold_metrics]
            roc_vals = [fm['roc_auc_macro'] for fm in fold_metrics]
            pr_vals = [fm['pr_auc_macro'] for fm in fold_metrics]
            ece_vals = [fm['ece_15'] for fm in fold_metrics]
            brier_vals = [fm['brier_score'] for fm in fold_metrics]

            rows.append({
                'model_id': model_id,
                'model_name': name,
                'backend': 'pytorch_gpu_tf32',
                'dataset': dataset,
                'eval_type': 'cv_5fold_mean',
                'log_loss': float(np.mean(ll_vals)),
                'log_loss_std': float(np.std(ll_vals, ddof=1)),
                'roc_auc_macro': float(np.mean(roc_vals)),
                'roc_auc_macro_std': float(np.std(roc_vals, ddof=1)),
                'pr_auc_macro': float(np.mean(pr_vals)),
                'pr_auc_macro_std': float(np.std(pr_vals, ddof=1)),
                'ece_15': float(np.mean(ece_vals)),
                'ece_15_std': float(np.std(ece_vals, ddof=1)),
                'brier_score': float(np.mean(brier_vals)),
                'brier_score_std': float(np.std(brier_vals, ddof=1)),
                'source_files': ';'.join(files)
            })

    # Ordenar y guardar
    order_dict = {'campeon_historico': 0, 'campeon_cv': 1, 'trial_21_cv': 2, 'final_model_pytorch': 3, 'final_model_onnx': 4}
    df = pd.DataFrame(rows)
    df['sort_order'] = df['model_id'].map(order_dict)
    df = df.sort_values(by=['sort_order', 'dataset']).drop(columns=['sort_order'])
    df.to_csv(out_csv, index=False)
    print(f"Tabla maestra de métricas probabilísticas generada en: {out_csv}")
    return df

if __name__ == '__main__':
    generate_prob_metrics_master_table()
