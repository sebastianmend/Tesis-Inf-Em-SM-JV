"""
scripts/compute_final_model_stats.py

Calcula intervalos de confianza Bootstrap (1000 remuestreos, semilla 42)
y prueba de McNemar contra el campeón histórico para el modelo final exacto
tanto en PyTorch GPU (TF32) como en ONNX Runtime CPU FP32.
Guarda resultados en results/final/final_model_statistical_tests.json cumpliendo R13.
"""

import json
import hashlib
import datetime
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from scipy import stats

def get_sha256(filepath):
    p = Path(filepath)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def run():
    raf_final = np.load('results/final/final_model_preds_raf.npz')
    fer_final = np.load('results/final/final_model_preds_fer.npz')
    
    raf_hist = np.load('results/preds/V2_Test-RAF.npz')
    fer_hist = np.load('results/preds/V2_Test-FER.npz')
    
    onnx_raf_preds = np.argmax(np.load('results/final/logits/hibrido_raf_logits.npy'), axis=1)
    onnx_fer_preds = np.argmax(np.load('results/final/logits/hibrido_fer_logits.npy'), axis=1)

    results = {}
    
    # 1. PyTorch GPU (TF32)
    for tag, final_npz, hist_npz in [('raf_test', raf_final, raf_hist), ('fer_test', fer_final, fer_hist)]:
        y_true = final_npz['y_true']
        y_pred = final_npz['y_pred']
        n = len(y_true)
        
        rng = np.random.RandomState(42)
        boot_accs = []
        boot_f1s = []
        for _ in range(1000):
            idx = rng.randint(0, n, size=n)
            boot_accs.append(accuracy_score(y_true[idx], y_pred[idx]))
            boot_f1s.append(f1_score(y_true[idx], y_pred[idx], average='macro', zero_division=0))
            
        acc_ci_low = float(np.percentile(boot_accs, 2.5))
        acc_ci_high = float(np.percentile(boot_accs, 97.5))
        f1_ci_low = float(np.percentile(boot_f1s, 2.5))
        f1_ci_high = float(np.percentile(boot_f1s, 97.5))
        
        y_hist = hist_npz['y_pred']
        correct_final = (y_pred == y_true)
        correct_hist = (y_hist == y_true)
        
        b = int(np.sum(correct_final & (~correct_hist)))
        c = int(np.sum((~correct_final) & correct_hist))
        both_corr = int(np.sum(correct_final & correct_hist))
        both_wrong = int(np.sum((~correct_final) & (~correct_hist)))
        
        chi2_stat = float(((abs(b - c) - 1.0) ** 2) / (b + c)) if (b + c) > 0 else 0.0
        p_val = float(1.0 - stats.chi2.cdf(chi2_stat, df=1))
        
        results[tag] = {
            'backend': 'pytorch_gpu_tf32',
            'bootstrap_ic95': {
                'n_resamples': 1000,
                'seed': 42,
                'accuracy': {'point': float(accuracy_score(y_true, y_pred)), 'ci_low': acc_ci_low, 'ci_high': acc_ci_high},
                'f1_macro': {'point': float(f1_score(y_true, y_pred, average='macro', zero_division=0)), 'ci_low': f1_ci_low, 'ci_high': f1_ci_high}
            },
            'mcnemar_vs_campeon_historico': {
                'b_final_only': b,
                'c_hist_only': c,
                'both_correct': both_corr,
                'both_wrong': both_wrong,
                'chi2_stat': chi2_stat,
                'p_value': p_val
            }
        }

    # 2. ONNX CPU FP32
    for tag, y_true, onnx_p, hist_npz in [('onnx_raf_test', raf_final['y_true'], onnx_raf_preds, raf_hist), 
                                         ('onnx_fer_test', fer_final['y_true'], onnx_fer_preds, fer_hist)]:
        n = len(y_true)
        rng = np.random.RandomState(42)
        boot_accs = []
        boot_f1s = []
        for _ in range(1000):
            idx = rng.randint(0, n, size=n)
            boot_accs.append(accuracy_score(y_true[idx], onnx_p[idx]))
            boot_f1s.append(f1_score(y_true[idx], onnx_p[idx], average='macro', zero_division=0))
            
        acc_ci_low = float(np.percentile(boot_accs, 2.5))
        acc_ci_high = float(np.percentile(boot_accs, 97.5))
        f1_ci_low = float(np.percentile(boot_f1s, 2.5))
        f1_ci_high = float(np.percentile(boot_f1s, 97.5))
        
        y_hist = hist_npz['y_pred']
        correct_onnx = (onnx_p == y_true)
        correct_hist = (y_hist == y_true)
        
        b = int(np.sum(correct_onnx & (~correct_hist)))
        c = int(np.sum((~correct_onnx) & correct_hist))
        both_corr = int(np.sum(correct_onnx & correct_hist))
        both_wrong = int(np.sum((~correct_onnx) & (~correct_hist)))
        
        chi2_stat = float(((abs(b - c) - 1.0) ** 2) / (b + c)) if (b + c) > 0 else 0.0
        p_val = float(1.0 - stats.chi2.cdf(chi2_stat, df=1))
        
        results[tag] = {
            'backend': 'onnx_cpu_fp32',
            'bootstrap_ic95': {
                'n_resamples': 1000,
                'seed': 42,
                'accuracy': {'point': float(accuracy_score(y_true, onnx_p)), 'ci_low': acc_ci_low, 'ci_high': acc_ci_high},
                'f1_macro': {'point': float(f1_score(y_true, onnx_p, average='macro', zero_division=0)), 'ci_low': f1_ci_low, 'ci_high': f1_ci_high}
            },
            'mcnemar_vs_campeon_historico': {
                'b_final_only': b,
                'c_hist_only': c,
                'both_correct': both_corr,
                'both_wrong': both_wrong,
                'chi2_stat': chi2_stat,
                'p_value': p_val
            }
        }

    results['generated_by'] = 'scripts/compute_final_model_stats.py'
    results['generated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    results['input_hashes'] = {
        'results/final/final_model_preds_raf.npz': get_sha256('results/final/final_model_preds_raf.npz'),
        'results/final/final_model_preds_fer.npz': get_sha256('results/final/final_model_preds_fer.npz'),
        'results/final/logits/hibrido_raf_logits.npy': get_sha256('results/final/logits/hibrido_raf_logits.npy'),
        'results/final/logits/hibrido_fer_logits.npy': get_sha256('results/final/logits/hibrido_fer_logits.npy')
    }

    out_p = Path('results/final/final_model_statistical_tests.json')
    with open(out_p, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Pruebas estadísticas guardadas en: {out_p}")
    print(f"RAF PyTorch: {results['raf_test']['bootstrap_ic95']['accuracy']}")
    print(f"RAF ONNX:    {results['onnx_raf_test']['bootstrap_ic95']['accuracy']}")
    print(f"FER PyTorch: {results['fer_test']['bootstrap_ic95']['accuracy']}")
    print(f"FER ONNX:    {results['onnx_fer_test']['bootstrap_ic95']['accuracy']}")

if __name__ == '__main__':
    run()
