import os
import sys
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def analyze_model_preds(npz_path, model_name, split_name):
    data = np.load(npz_path)
    y_true = data['y_true']
    y_pred = data['y_pred']
    probs = data['probs']

    # 1. Flujos de error
    results = {
        'model': model_name,
        'split': split_name,
        'total_samples': len(y_true),
        'classes': {}
    }

    # Top1 - Top2 margin
    sorted_probs = np.sort(probs, axis=1)
    max_probs = sorted_probs[:, -1]
    margins = sorted_probs[:, -1] - sorted_probs[:, -2]

    for c_idx, c_name in enumerate(CLASSES):
        real_count = int(np.sum(y_true == c_idx))
        pred_count = int(np.sum(y_pred == c_idx))
        ratio = float(pred_count / real_count) if real_count > 0 else 0.0

        # False positives: predicted c_idx but true is something else
        fp_mask = (y_pred == c_idx) & (y_true != c_idx)
        fp_count = int(np.sum(fp_mask))
        fp_origins = {}
        if fp_count > 0:
            for orig_idx, orig_name in enumerate(CLASSES):
                if orig_idx != c_idx:
                    cnt = int(np.sum((y_pred == c_idx) & (y_true == orig_idx)))
                    if cnt > 0:
                        fp_origins[orig_name] = {
                            'count': cnt,
                            'pct_of_fp': float(cnt / fp_count * 100.0)
                        }

        # True positives
        tp_mask = (y_pred == c_idx) & (y_true == c_idx)
        tp_count = int(np.sum(tp_mask))

        # False negatives: true c_idx but predicted something else
        fn_mask = (y_true == c_idx) & (y_pred != c_idx)
        fn_count = int(np.sum(fn_mask))
        fn_destinations = {}
        if fn_count > 0:
            for dest_idx, dest_name in enumerate(CLASSES):
                if dest_idx != c_idx:
                    cnt = int(np.sum((y_true == c_idx) & (y_pred == dest_idx)))
                    if cnt > 0:
                        fn_destinations[dest_name] = {
                            'count': cnt,
                            'pct_of_fn': float(cnt / fn_count * 100.0)
                        }

        # Confidence analysis for this class predictions
        pred_mask = (y_pred == c_idx)
        if np.sum(pred_mask) > 0:
            cls_max_prob = max_probs[pred_mask]
            cls_margins = margins[pred_mask]
            mean_prob = float(np.mean(cls_max_prob))
            mean_margin = float(np.mean(cls_margins))
            low_margin_pct = float(np.sum(cls_margins < 0.2) / len(cls_margins) * 100.0)
        else:
            mean_prob, mean_margin, low_margin_pct = 0.0, 0.0, 0.0

        # FP specific confidence
        if fp_count > 0:
            fp_cls_margins = margins[fp_mask]
            fp_mean_margin = float(np.mean(fp_cls_margins))
            fp_low_margin_pct = float(np.sum(fp_cls_margins < 0.2) / fp_count * 100.0)
        else:
            fp_mean_margin, fp_low_margin_pct = 0.0, 0.0

        results['classes'][c_name] = {
            'real_count': real_count,
            'pred_count': pred_count,
            'pred_real_ratio': ratio,
            'tp': tp_count,
            'fp': fp_count,
            'fn': fn_count,
            'fp_origins': fp_origins,
            'fn_destinations': fn_destinations,
            'mean_confidence': mean_prob,
            'mean_margin': mean_margin,
            'low_margin_pct': low_margin_pct,
            'fp_mean_margin': fp_mean_margin,
            'fp_low_margin_pct': fp_low_margin_pct
        }

    return results

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    out_dir = Path('results/fase2')
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== FASE 2: DIAGNÓSTICO DE FLUJOS DE ERROR Y CONFIANZA ===")

    models = ['V1', 'V2', 'Optuna2']
    splits = ['Test-RAF', 'Test-FER', 'Val']

    all_diagnostics = {}

    for m in models:
        all_diagnostics[m] = {}
        for s in splits:
            npz_path = Path(f'results/preds/{m}_{s}.npz')
            if npz_path.exists():
                print(f"Analizando {m} en {s}...")
                diag = analyze_model_preds(npz_path, m, s)
                all_diagnostics[m][s] = diag

    with open(out_dir / 'diagnostico_flujos_error.json', 'w', encoding='utf-8') as f:
        json.dump(all_diagnostics, f, indent=2)

    print(f"Resultados de diagnóstico guardados en {out_dir / 'diagnostico_flujos_error.json'}")

if __name__ == '__main__':
    main()
