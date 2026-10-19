"""
scripts/generate_disgust_breakdown_onnx.py

Genera results/final/disgust_breakdown_onnx.json a partir de los logits ONNX oficiales
(results/final/logits/hibrido_raf_logits.npy y hibrido_fer_logits.npy).
Calcula:
- backend: "onnx_cpu_fp32"
- Para RAF-DB Test y FER-2013 Test:
  * Desglose completo de Disgust (clase 1): predichos, TP, recall, ratio y desglose por clase real.
  * Desglose completo de Surprise (clase 6): predichos, TP, recall, ratio y desglose por clase real.
Sella generated_by y hashes SHA-256 de los insumos (R13).
"""

import os
import json
import hashlib
import datetime
from pathlib import Path
import numpy as np
from torchvision.datasets import ImageFolder

REPO_ROOT = Path(__file__).resolve().parent.parent
CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def compute_emotion_breakdown(logits, targets, class_idx, class_name):
    preds = np.argmax(logits, axis=1)
    real_mask = (targets == class_idx)
    pred_mask = (preds == class_idx)
    
    tp = int(np.sum(real_mask & pred_mask))
    total_real = int(np.sum(real_mask))
    total_pred = int(np.sum(pred_mask))
    
    recall = float(tp / total_real) if total_real > 0 else 0.0
    ratio = float(total_pred / total_real) if total_real > 0 else 0.0
    
    breakdown = {}
    sum_check = 0
    for c_idx, c_name in enumerate(CLASSES):
        count = int(np.sum(pred_mask & (targets == c_idx)))
        sum_check += count
        pct = float(count / total_pred * 100.0) if total_pred > 0 else 0.0
        breakdown[c_name] = {
            'count': count,
            'percentage_of_predicted': pct
        }
    
    return {
        'emotion': class_name,
        'class_index': class_idx,
        'total_real': total_real,
        'total_pred': total_pred,
        'sum_counts_check': sum_check,
        'true_positives': tp,
        'recall': round(recall, 4),
        'recall_percentage': round(recall * 100.0, 2),
        'pred_real_ratio': round(ratio, 4),
        'pred_real_ratio_formatted': f"{ratio:.2f}x",
        'breakdown_by_real_class': breakdown
    }

def main():
    raf_test_dir = REPO_ROOT / 'data/RAF-DB/DATASET/test'
    fer_test_dir = REPO_ROOT / 'data/FER-2013/test'
    
    raf_logits_path = REPO_ROOT / 'results/final/logits/hibrido_raf_logits.npy'
    fer_logits_path = REPO_ROOT / 'results/final/logits/hibrido_fer_logits.npy'
    
    print("Cargando targets de evaluación...")
    raf_ds = ImageFolder(root=str(raf_test_dir))
    raf_targets = np.array(raf_ds.targets)
    
    fer_ds = ImageFolder(root=str(fer_test_dir))
    fer_targets = np.array(fer_ds.targets)
    
    print(f"Cargando logits ONNX: RAF={raf_logits_path.name}, FER={fer_logits_path.name}")
    raf_logits = np.load(raf_logits_path)
    fer_logits = np.load(fer_logits_path)
    
    # RAF
    raf_disgust = compute_emotion_breakdown(raf_logits, raf_targets, 1, 'Disgust')
    raf_surprise = compute_emotion_breakdown(raf_logits, raf_targets, 6, 'Surprise')
    
    # FER
    fer_disgust = compute_emotion_breakdown(fer_logits, fer_targets, 1, 'Disgust')
    fer_surprise = compute_emotion_breakdown(fer_logits, fer_targets, 6, 'Surprise')
    
    data = {
        'generated_by': 'scripts/generate_disgust_breakdown_onnx.py',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'input_hashes': {
            'results/final/logits/hibrido_raf_logits.npy': compute_sha256(raf_logits_path),
            'results/final/logits/hibrido_fer_logits.npy': compute_sha256(fer_logits_path)
        },
        'backend': 'onnx_cpu_fp32',
        'model_id': 'best_model_trial21_seed42.onnx',
        'raf_test': {
            'dataset_name': 'RAF-DB Test (In-Domain)',
            'total_samples': len(raf_targets),
            'disgust': raf_disgust,
            'surprise': raf_surprise
        },
        'fer_test': {
            'dataset_name': 'FER-2013 Test (Cross-Domain)',
            'total_samples': len(fer_targets),
            'disgust': fer_disgust,
            'surprise': fer_surprise
        }
    }
    
    out_path = REPO_ROOT / 'results/final/disgust_breakdown_onnx.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    print(f"Archivo guardado exitosamente en: {out_path}")
    print(f"  RAF Disgust Pred: {raf_disgust['total_pred']} (Ratio: {raf_disgust['pred_real_ratio_formatted']})")
    print(f"  FER Disgust Pred: {fer_disgust['total_pred']} (Ratio: {fer_disgust['pred_real_ratio_formatted']})")
    print(f"  FER Surprise Pred: {fer_surprise['total_pred']} (Ratio: {fer_surprise['pred_real_ratio_formatted']})")

if __name__ == '__main__':
    main()
