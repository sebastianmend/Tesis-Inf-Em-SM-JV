"""
scripts/analyze_cv_test_results.py

Cálculo estadístico riguroso para la Validación Cruzada Estratificada de 5 Folds:
- Diferencia de medias con intervalo de confianza al 95%.
- Test t pareado estándar.
- Corrección de Nadeau & Bengio (2003) para solapamiento de CV:
    t_NB = mean(d) / sqrt(var(d) * (1/K + n_test/n_train))
    con K=5 folds: n_test/n_train = 0.2 / 0.8 = 0.25, factor = 0.20 + 0.25 = 0.45.
    Equivale a t_pareado / 1.5, con df = K - 1 = 4.
- Corrección step-down de Holm-Bonferroni para la familia de m=16 métricas.
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy import stats

def compute_ci(data, confidence=0.95):
    n = len(data)
    m = float(np.mean(data))
    s = float(np.std(data, ddof=1)) if n > 1 else 0.0
    dof = n - 1
    t_crit = float(stats.t.ppf((1 + confidence) / 2, dof)) if n > 1 else 0.0
    margin = t_crit * (s / math.sqrt(n)) if n > 1 else 0.0
    return m, s, (m - margin, m + margin)

def nb_corrected_ttest(diffs, K=5, n_train=4, n_test=1):
    """
    Nadeau & Bengio (2003) corrected t-test for cross-validation.
    factor = 1/K + n_test/n_train = 0.2 + 0.25 = 0.45.
    t_NB = mean(d) / sqrt(var(d) * 0.45) = t_paired / 1.5.
    """
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    var_diff = float(np.var(diffs, ddof=1))
    correction_factor = (1.0 / K) + (float(n_test) / float(n_train))
    corrected_var = var_diff * correction_factor
    corrected_se = math.sqrt(corrected_var)
    t_stat = mean_diff / corrected_se if corrected_se > 0 else 0.0
    p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=K - 1)))
    return t_stat, p_val, corrected_se

def holm_bonferroni_correction(p_values):
    """
    Aplica corrección step-down de Holm-Bonferroni a una lista de p-valores.
    Garantiza monotonicidad: p_adj[i] = min(1.0, max(p_adj[i-1], (m - i + 1) * p[i])).
    """
    m = len(p_values)
    indexed_p = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed_p):
        multiplier = m - rank
        p_adj = min(1.0, p_val * multiplier)
        running_max = max(running_max, p_adj)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted

def main():
    summary_path = Path('results/cv/test_metrics/cv_test_summary.json')
    if not summary_path.exists():
        print(f"Error: {summary_path} no existe aún.")
        return

    with open(summary_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    report = {'datasets': {}}

    metric_keys = [
        ('accuracy', 'Accuracy'),
        ('balanced_accuracy', 'Balanced Accuracy'),
        ('f1_macro', 'F1-Macro'),
        ('f1_weighted', 'F1-Weighted'),
        ('roc_auc_macro', 'ROC-AUC Macro'),
        ('log_loss', 'Log-Loss'),
        ('disgust_f1', 'Disgust F1'),
        ('disgust_precision', 'Disgust Precision'),
        ('disgust_recall', 'Disgust Recall'),
        ('disgust_ratio', 'Disgust Pred/Real Ratio'),
        ('surprise_f1', 'Surprise F1'),
        ('surprise_precision', 'Surprise Precision'),
        ('surprise_recall', 'Surprise Recall'),
        ('surprise_ratio', 'Surprise Pred/Real Ratio'),
        ('neutral_to_disgust', 'Tasa Neutral->Disgust'),
        ('neutral_to_surprise', 'Tasa Neutral->Surprise')
    ]

    def extract_vals(folds, m_key):
        res = []
        for f in folds:
            if m_key == 'disgust_f1': res.append(f['per_class']['Disgust']['f1'])
            elif m_key == 'disgust_precision': res.append(f['per_class']['Disgust']['precision'])
            elif m_key == 'disgust_recall': res.append(f['per_class']['Disgust']['recall'])
            elif m_key == 'disgust_ratio': res.append(f['disgust_ratio_pred_real'])
            elif m_key == 'surprise_f1': res.append(f['per_class']['Surprise']['f1'])
            elif m_key == 'surprise_precision': res.append(f['per_class']['Surprise']['precision'])
            elif m_key == 'surprise_recall': res.append(f['per_class']['Surprise']['recall'])
            elif m_key == 'surprise_ratio': res.append(f['surprise_ratio_pred_real'])
            elif m_key == 'neutral_to_disgust': res.append(f['rate_neutral_to_disgust'])
            elif m_key == 'neutral_to_surprise': res.append(f['rate_neutral_to_surprise'])
            else: res.append(f[m_key])
        return res

    def extract_single(f_dict, m_key):
        if not f_dict: return None
        if m_key == 'disgust_f1': return f_dict['per_class']['Disgust']['f1']
        elif m_key == 'disgust_precision': return f_dict['per_class']['Disgust']['precision']
        elif m_key == 'disgust_recall': return f_dict['per_class']['Disgust']['recall']
        elif m_key == 'disgust_ratio': return f_dict['disgust_ratio_pred_real']
        elif m_key == 'surprise_f1': return f_dict['per_class']['Surprise']['f1']
        elif m_key == 'surprise_precision': return f_dict['per_class']['Surprise']['precision']
        elif m_key == 'surprise_recall': return f_dict['per_class']['Surprise']['recall']
        elif m_key == 'surprise_ratio': return f_dict['surprise_ratio_pred_real']
        elif m_key == 'neutral_to_disgust': return f_dict['rate_neutral_to_disgust']
        elif m_key == 'neutral_to_surprise': return f_dict['rate_neutral_to_surprise']
        else: return f_dict.get(m_key)

    for ds_key, ds_title in [('raf_test', 'RAF-DB Test (In-Domain, N=3068)'), ('fer_test', 'FER-2013 Test (Cross-Domain, N=7178)')]:
        report['datasets'][ds_key] = {'title': ds_title, 'metrics': {}}
        t21_folds = data['trial_21'][ds_key]
        camp_folds = data['campeon'][ds_key]
        orig = data.get('campeon_original_historico', {}).get(ds_key, {})

        raw_p_values = []
        computed_metrics = []

        for m_key, m_label in metric_keys:
            vals_t21 = extract_vals(t21_folds, m_key)
            vals_camp = extract_vals(camp_folds, m_key)
            val_orig = extract_single(orig, m_key)

            m_t21, s_t21, ci_t21 = compute_ci(vals_t21)
            m_camp, s_camp, ci_camp = compute_ci(vals_camp)

            diffs = [v1 - v2 for v1, v2 in zip(vals_t21, vals_camp)]
            paired_t = stats.ttest_rel(vals_t21, vals_camp)
            nb_t, nb_p, nb_se = nb_corrected_ttest(diffs, K=5, n_train=4, n_test=1)

            raw_p_values.append(nb_p)
            computed_metrics.append({
                'key': m_key,
                'label': m_label,
                'trial_21': {'mean': m_t21, 'std': s_t21, 'ci95': ci_t21, 'values': vals_t21},
                'campeon_cv': {'mean': m_camp, 'std': s_camp, 'ci95': ci_camp, 'values': vals_camp},
                'campeon_original': val_orig,
                'delta_mean': float(np.mean(diffs)),
                'paired_t_stat': float(paired_t.statistic),
                'paired_p_val': float(paired_t.pvalue),
                'nb_t_stat': nb_t,
                'nb_p_val': nb_p,
                'nb_se': nb_se
            })

        # Corrección de Holm para la familia de m=16 métricas
        holm_p_values = holm_bonferroni_correction(raw_p_values)

        for cm, p_holm in zip(computed_metrics, holm_p_values):
            cm['nb_p_holm'] = p_holm
            cm['family_size_m'] = len(metric_keys)
            report['datasets'][ds_key]['metrics'][cm['key']] = cm

        report['datasets'][ds_key]['backend'] = 'pytorch_gpu_tf32'

    report['backend'] = 'pytorch_gpu_tf32'
    out_file = Path('results/cv/test_metrics/cv_test_statistical_report.json')
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(f"Reporte estadístico generado en: {out_file}")

if __name__ == '__main__':
    main()
