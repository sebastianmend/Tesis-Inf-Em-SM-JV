"""
scripts/generate_disgust_breakdown.py

Calcula el desglose exhaustivo y reproducible de falsos positivos y verdaderos positivos
de la clase Asco (Disgust) para el modelo final oficial a partir de las predicciones
primarias guardadas en 'results/final/final_model_preds_raf.npz' y 'results/final/final_model_preds_fer.npz' (Bloques A7, E1):
- Control FER: 373 predichos, 49 TP (Recall: 44.14%, Ratio: 3.3604x).
- Control RAF: 169 predichos, 93 TP (Recall: 58.13%, Ratio: 1.0562x), suma exacta = 169.
- Guarda el resultado en 'results/final/disgust_breakdown_official.json'.
"""

import json
from pathlib import Path
import numpy as np

def main():
    repo_root = Path(__file__).resolve().parent.parent

    p_raf = repo_root / 'results/final/final_model_preds_raf.npz'
    p_fer = repo_root / 'results/final/final_model_preds_fer.npz'

    if not p_raf.exists() or not p_fer.exists():
        raise FileNotFoundError("No se encontraron los archivos npz primarios del modelo final.")

    d_raf = np.load(p_raf)
    d_fer = np.load(p_fer)

    classes = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

    def process_disgust_column(y_true, y_pred, dataset_name):
        mask_pred_disgust = (y_pred == 1)
        total_pred_disgust = int(np.sum(mask_pred_disgust))
        total_real_disgust = int(np.sum(y_true == 1))

        true_labels_for_pred_disgust = y_true[mask_pred_disgust]
        counts_by_real = [int(np.sum(true_labels_for_pred_disgust == c)) for c in range(7)]

        tp = counts_by_real[1]
        recall = tp / total_real_disgust if total_real_disgust > 0 else 0.0
        ratio = total_pred_disgust / total_real_disgust if total_real_disgust > 0 else 0.0

        by_class_dict = {}
        for idx, c_name in enumerate(classes):
            cnt = counts_by_real[idx]
            pct_of_pred = (cnt / total_pred_disgust * 100.0) if total_pred_disgust > 0 else 0.0
            by_class_dict[c_name] = {
                'count': cnt,
                'percentage_of_predicted_disgust': round(pct_of_pred, 2)
            }

        return {
            'dataset_name': dataset_name,
            'total_samples': int(len(y_true)),
            'total_real_disgust': total_real_disgust,
            'total_pred_disgust': total_pred_disgust,
            'sum_counts_check': sum(counts_by_real),
            'true_positives': tp,
            'recall': round(recall, 4),
            'recall_percentage': round(recall * 100.0, 2),
            'pred_real_ratio': round(ratio, 4),
            'breakdown_by_real_class': by_class_dict
        }

    breakdown_raf = process_disgust_column(d_raf['y_true'], d_raf['y_pred'], 'RAF-DB Test (In-Domain)')
    breakdown_fer = process_disgust_column(d_fer['y_true'], d_fer['y_pred'], 'FER-2013 Test (Cross-Domain)')

    import hashlib
    import datetime

    def compute_sha256(filepath):
        h = hashlib.sha256()
        with open(filepath, 'rb') as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    out_data = {
        'generated_by': 'scripts/generate_disgust_breakdown.py',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'input_hashes': {
            'results/final/final_model_preds_raf.npz': compute_sha256(p_raf),
            'results/final/final_model_preds_fer.npz': compute_sha256(p_fer)
        },
        'model_id': 'final_model_trial21_seed42',
        'source_files': {
            'raf': 'results/final/final_model_preds_raf.npz',
            'fer': 'results/final/final_model_preds_fer.npz'
        },
        'raf_test': breakdown_raf,
        'fer_test': breakdown_fer
    }

    out_json = repo_root / 'results/final/disgust_breakdown_official.json'
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)

    print(f"Desglose oficial de Disgust guardado en: {out_json}")
    print(f"  RAF: Pred={breakdown_raf['total_pred_disgust']} (Suma={breakdown_raf['sum_counts_check']}), TP={breakdown_raf['true_positives']}")
    print(f"  FER: Pred={breakdown_fer['total_pred_disgust']} (Suma={breakdown_fer['sum_counts_check']}), TP={breakdown_fer['true_positives']}")

if __name__ == '__main__':
    main()
