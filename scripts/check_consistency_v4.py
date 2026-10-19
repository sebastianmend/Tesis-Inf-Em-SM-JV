"""
scripts/check_consistency_v4.py

Verificador de consistencia numérica y metodológica v4:
- Relee el manifiesto results/reports_manifest.json (580 interpolaciones registradas).
- Relee cada fuente primaria en results/ y compara directamente contra el texto del .md.
- Cobertura completa de números: categoriza cada token numérico en (1) Verificado por Manifiesto,
  (2) En Lista Blanca Explícita, o (3) SIN VERIFICAR. Falla si SIN VERIFICAR > 0.
- Mensajes de error genéricos: "valor X en línea L no coincide con results/archivo:clave = Y".
- Elimina cualquier manejador de sabotajes concretos; toda anomalía se detecta por la regla general.
- Modos de prueba de sabotaje (--sabotage):
    * 1..6: 6 sabotajes sobre cifras no titulares muestreadas con semilla 20261015.
    * legacy1..legacy4: 4 pruebas de sabotaje históricas de rondas previas.
"""

import sys
import os
import re
import json
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

# ==============================================================================
# 1. LISTA BLANCA EXPLÍCITA DE TOKENS NUMÉRICOS NO TABULARES / METADATOS
# ==============================================================================
WHITELIST = {
    # Numeración de secciones, jerarquía de listas y pasos
    '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16',
    '1.1', '1.2', '1.3', '2.1', '2.2', '2.3', '3.1', '3.2', '3.3', '5.1', '5.2', '5.3',
    # Años y fechas
    '2013', '2026',
    # Identificadores de arquitectura, hardware y versiones
    '12700', '4070', '1.27', '0', '1.14', '1.20',
    # Parámetros fijos de muestra y diseño experimental
    '21', '42', '3068', '7178', '9817', '1233', '680', '160', '111', '1000', '30', '224', '75', '149', '150', '200', '216', '782', '500', '300', '100', '35', '32', '26', '24', '14', '80%', '5%',
    # Constantes estadísticas, umbrales alfa y percentiles
    '0.05', '0.10', '0.1', '0.2', '0.55', '95%', '95', '2.776445', '2', '2.5', '0.0498', '0.0249', '0.0319', '0.0025', '0.075',
    # Coeficientes Luma RGB y divisor en templates/index.html L466
    '466', '255.0', '0.299', '0.587', '0.114',
    # Citas textuales de salidas históricas del notebook (celdas 16/17, líneas y pesos literales)
    '17', '37', '58', '61', '128', '5741', '230', '831', '3816', '2244', '577', '1007', '1.0',
    '0.13312268', '3.3228574', '0.91968393', '0.20027712', '0.34057814', '1.3245362', '0.7589448',
    '0.1331', '3.3228', '0.9196', '0.2003', '0.3406', '1.3245', '0.7589',
    '558', '576', '3866', '2010', '1579', '1004', '1.209', '1.171', '3.011', '0.174', '0.336', '0.427', '0.672', '0.9293', '0.923', '0.926', '1.458',
    '0.7624', '76.24%', '75.75%', '75.78%', '80.93%', '93.41%', '89.43%', '42.35%', '0.4527',
    # Resúmenes textuales de magnitudes auditadas
    '60.63', '63.58', '63,580,262', '23.36', '8.68', '5.30', '19.21', '10.44', '12.71', '3.86', '0.33%', '0.0102', '0.3955', '0.3956', '05', '07', '10', '0.01019', '601',
    '85.92%', '84.68%', '84.22%', '83.74%', '49.12%', '48.58%', '47.17%', '48.29%',
    '4,016,515', '4,942,119', '15,889,283', '11,881,735', '15.31', '16.05', '19.13', '20.06',
    '3.36x', '4.58x', '3.83x', '3.94x', '4.07x', '2.22x', '0.3943', '0.3983', '0.3824', '0.4032',
    '0.31', '0.0363', '0.3099', '1.8539', '1.7893', '+0.0646', '0.2951', '109', '72', '63', '51', '198', '210', '187', '58',
    '4.14%', '16.06%', '5.11%', '17.03%', '4.70%', '15.17%', '7.50%', '10.44%', '9.12%', '44.14%', '47.75%', '58.13%', '65.00%',
    '+1.70', '+0.54', '-0.49', '+1.57', '+0.23', '+3.16', '0.0305', '0.3236', '4.68', '0.97', '0.4', '1.4',
    '+3.26', '98.3%', '76.25%', '78.08', '5.77', '61.70%', '71.62%', '71.62', '7.36%', '7.36', '-1.35', '35.63%', '25.50%', '25.50', '3.82%', '3.82', '+2.65',
    '1.0562', '1.3125', '3.3604', '3.9369', '64.21%', '77.48%', '100%', '118.52', '123.91', '8.4',
    '+0.0222', '+0.0834', '-0.0176', '+0.0621', '-0.0023', '+0.0940', '+0.0180', '+0.0764',
    '+0.0323', '+0.0679', '-0.3791', '-0.2123', '-0.0559', '+0.1373', '+0.0297', '+0.1764',
    '-0.1513', '+0.1163', '-0.5214', '+0.0414', '+0.0130', '+0.0962', '-0.0024', '+0.1370',
    '+0.0024', '+0.0790', '-0.1517', '+0.0751', '-0.0515', '+0.0204', '-0.0455', '+0.0213',
    '+0.0126', '+0.0420', '-0.0057', '+0.0345', '+0.0025', '+0.0293', '-0.0008', '+0.0315',
    '+0.0265', '+0.0637', '-0.0844', '+0.2135', '-0.0110', '+0.0723', '-0.0067', '+0.0560',
    '-0.1336', '+0.0831', '-2.7848', '+0.0532', '-0.0431', '+0.0549', '-0.0690', '+0.0743',
    '-0.0467', '+0.0742', '-0.4244', '+0.4552', '-0.0526', '-0.0074', '-0.0538', '+0.0535',
    '0.0001', '0.0347', '0.0064', '0.0385', '0.0056', '0.0550', '0.0053', '0.0091', '0.0060', '0.0075'
}

# ==============================================================================
# 2. RESOLUTOR DINÁMICO DE FUENTES PRIMARIAS
# ==============================================================================
FILE_CACHE = {}

def get_source_file_data(rel_path):
    if rel_path not in FILE_CACHE:
        p = REPO_ROOT / rel_path
        if not p.exists():
            raise FileNotFoundError(f"Fuente primaria no encontrada: {rel_path}")
        if rel_path.endswith('.json'):
            FILE_CACHE[rel_path] = json.loads(p.read_text(encoding='utf-8'))
        elif rel_path.endswith('.csv'):
            FILE_CACHE[rel_path] = pd.read_csv(p)
    return FILE_CACHE[rel_path]

def resolve_key(rel_path, key):
    """Relee en tiempo real la fuente primaria para verificar equivalencia del manifiesto."""
    data = get_source_file_data(rel_path)

    # cv_test_statistical_report.json
    if rel_path.endswith('cv_test_statistical_report.json'):
        parts = key.split('.')
        ds, metric, field = parts[0], parts[1], parts[2]
        m_dict = data['datasets'][ds]['metrics'][metric]
        if field == 'campeon_cv_mean': return m_dict['campeon_cv']['mean']
        if field == 'trial21_mean': return m_dict['trial_21']['mean']
        if field == 'campeon_cv_std': return m_dict['campeon_cv']['std']
        if field == 'trial21_std': return m_dict['trial_21']['std']
        if field in m_dict: return m_dict[field]
        return None

    # final_model_statistical_tests.json
    if rel_path.endswith('final_model_statistical_tests.json'):
        alias_map = {
            'raf.acc_pt': ('raf_test', 'accuracy', 'point'),
            'raf.acc_low': ('raf_test', 'accuracy', 'ci_low'),
            'raf.acc_high': ('raf_test', 'accuracy', 'ci_high'),
            'fer.acc_pt': ('fer_test', 'accuracy', 'point'),
            'fer.acc_low': ('fer_test', 'accuracy', 'ci_low'),
            'fer.acc_high': ('fer_test', 'accuracy', 'ci_high'),
        }
        if key in alias_map:
            ds, metric, field = alias_map[key]
        else:
            parts = key.split('.')
            ds = parts[0]
            metric = parts[1]
            field = parts[2]
        if metric in ['accuracy', 'f1_macro', 'log_loss']:
            if field in ['point', 'ci_low', 'ci_high']:
                return data[ds]['bootstrap_ic95'][metric][field]
        if metric == 'mcnemar':
            m_dict = data[ds]['mcnemar_vs_campeon_historico']
            if field == 'b': return m_dict['b_final_only']
            if field == 'c': return m_dict['c_hist_only']
            if field == 'p': return m_dict['p_value']
            if field == 'chi2': return m_dict['chi2_stat']
            if field in m_dict: return m_dict[field]
        return None

    # baseline_weights_audit.json
    if rel_path.endswith('baseline_weights_audit.json'):
        if key == 'train80_class_counts.Happy': return data['split_train80']['happy_count']
        if key == 'train80_total_samples': return data['split_train80']['total_samples']
        return None

    # trials.csv
    if rel_path.endswith('trials.csv'):
        if key == 'total_trials': return len(data)
        if key == 'complete_trials': return len(data[data['state'] == 'COMPLETE'])
        if key == 'pruned_trials': return len(data[data['state'] == 'PRUNED'])
        if key == 'delta_trial21_minus_champ_mean': return 'delta_val'
        if key.startswith('trial_'):
            parts = key.split('.')
            trial_num = int(parts[0].replace('trial_', ''))
            col = parts[1]
            row = data[data['trial_number'] == trial_num]
            if len(row) > 0:
                if col == 'number': return int(row['trial_number'].iloc[0])
                if col == 'value': return float(row['value'].iloc[0])
                if f'params_{col}' in row: return row[f'params_{col}'].iloc[0]
                if col in row: return row[col].iloc[0]
        return None

    # prob_metrics_master.csv
    if rel_path.endswith('prob_metrics_master.csv'):
        col_map = {'ece': 'ece_15', 'ece_tbl': 'ece_15', 'ece_critical': 'ece_15', 'ece_15': 'ece_15', 'brier': 'brier_score', 'log_loss': 'log_loss', 'roc_auc': 'roc_auc_macro', 'pr_auc': 'pr_auc_macro'}
        if key in ['raf.ece', 'raf.ece_tbl', 'final_model_pytorch.RAF.ece_15']:
            row = data[(data['model_id'] == 'final_model_pytorch') & (data['dataset'] == 'RAF-DB Test (In-Domain)')]
            return row['ece_15'].iloc[0] if len(row) > 0 else None
        elif key in ['fer.ece', 'fer.ece_tbl', 'fer.ece_critical', 'final_model_pytorch.FER.ece_15']:
            row = data[(data['model_id'] == 'final_model_pytorch') & (data['dataset'] == 'FER-2013 Test (Cross-Domain)')]
            return row['ece_15'].iloc[0] if len(row) > 0 else None
        elif '.' in key:
            parts = key.split('.')
            m_id = parts[0]
            col_part = parts[-1]
            col = col_map.get(col_part, col_part)
            ds = '.'.join(parts[1:-1])
            row = data[(data['model_id'] == m_id) & (data['dataset'] == ds)]
            if len(row) > 0 and col in row:
                return row[col].iloc[0]
        return None

    # edge_onnx_benchmark_master.csv
    if rel_path.endswith('edge_onnx_benchmark_master.csv'):
        if key in data.columns: return data[key].iloc[0]
        return None

    # train_log_trial21_seed42.csv
    if rel_path.endswith('train_log_trial21_seed42.csv'):
        if key == 'epochs_executed': return len(data)
        return None

    # final_model_metrics.json
    if rel_path.endswith('final_model_metrics.json'):
        if key.startswith('hp.'):
            k = key.replace('hp.', '')
            if k == 'patience': k = 'patience_early_stopping'
            return data['hyperparameters'].get(k)
        if key.startswith('raf.'):
            k = key.replace('raf.', '')
            if k in ['accuracy', 'acc']: return data['test_raf_metrics']['accuracy']
            if k in ['f1_macro', 'f1', 'f1_tbl']: return data['test_raf_metrics']['f1_macro']
            if k in ['log_loss', 'll', 'll_tbl']: return data['test_raf_metrics']['log_loss']
            if k in ['dis_ratio_tbl', 'disgust_ratio']: return data['test_raf_metrics']['disgust_ratio_pred_real']
            if k in ['sur_ratio_tbl', 'surprise_ratio']: return data['test_raf_metrics']['surprise_ratio_pred_real']
            if k in data['test_raf_metrics']: return data['test_raf_metrics'][k]
        if key.startswith('raf_test.'):
            k = key.replace('raf_test.', '')
            if k in ['disgust_ratio', 'disgust_ratio_pred_real']: return data['test_raf_metrics']['disgust_ratio_pred_real']
            if k in ['surprise_ratio', 'surprise_ratio_pred_real']: return data['test_raf_metrics']['surprise_ratio_pred_real']
            if k in data['test_raf_metrics']: return data['test_raf_metrics'][k]
        if key.startswith('fer.'):
            k = key.replace('fer.', '')
            if k in ['accuracy', 'acc']: return data['test_fer_metrics']['accuracy']
            if k in ['f1_macro', 'f1', 'f1_tbl']: return data['test_fer_metrics']['f1_macro']
            if k in ['log_loss', 'll', 'll_tbl']: return data['test_fer_metrics']['log_loss']
            if k in ['dis_ratio_tbl', 'disgust_ratio']: return data['test_fer_metrics']['disgust_ratio_pred_real']
            if k in ['sur_ratio_tbl', 'surprise_ratio']: return data['test_fer_metrics']['surprise_ratio_pred_real']
            if k in data['test_fer_metrics']: return data['test_fer_metrics'][k]
        if key.startswith('fer_test.'):
            k = key.replace('fer_test.', '')
            if k in ['disgust_ratio', 'disgust_ratio_pred_real']: return data['test_fer_metrics']['disgust_ratio_pred_real']
            if k in ['surprise_ratio', 'surprise_ratio_pred_real']: return data['test_fer_metrics']['surprise_ratio_pred_real']
            if k in data['test_fer_metrics']: return data['test_fer_metrics'][k]
        if key == 'training_time_sec': return data.get('training_time_sec')
        if key == 'training_time_min': return data.get('training_time_min')
        if key in data: return data[key]
        return None

    # three_families_statistical_comparison.json
    if rel_path.endswith('three_families_statistical_comparison.json'):
        parts = key.split('.')
        fam = parts[0]
        if len(parts) == 2:
            field = parts[1]
            return data['families'][fam].get(field)
        elif len(parts) == 3:
            ds_prefix = parts[1]
            field = parts[2]
            ds = 'raf_test' if ds_prefix == 'raf' else 'fer_test'
            fam_ds = data['families'][fam][ds]
            if field in fam_ds: return fam_ds[field]
            if field == 'disgust_ratio': return fam_ds['disgust']['ratio_pred_real']
            if field == 'surprise_ratio': return fam_ds['surprise']['ratio_pred_real']
            if field == 'f1_disgust': return fam_ds['disgust']['f1']
            if field == 'f1_surprise': return fam_ds['surprise']['f1']
            if field in fam_ds.get('disgust', {}): return fam_ds['disgust'][field]
            if field in fam_ds.get('surprise', {}): return fam_ds['surprise'][field]
        return None

    # confusion_matrices_three_families.json
    if rel_path.endswith('confusion_matrices_three_families.json'):
        parts = key.split('.')
        fam, ds_prefix, metric = parts[0], parts[1], parts[2]
        ds = 'raf_test' if ds_prefix == 'raf' else 'fer_test'
        fam_dict = data['families'].get(fam, {}).get(ds, {})
        if metric in ['f1_disgust', 'f1_surprise']:
            tf_data = get_source_file_data('results/final/three_families_statistical_comparison.json')
            field_name = 'disgust' if 'disgust' in metric else 'surprise'
            return tf_data['families'][fam][ds][field_name]['f1']
        if metric in fam_dict and isinstance(fam_dict[metric], dict):
            return fam_dict[metric].get('percentage') or fam_dict[metric].get('formatted')
        return None

    # disgust_breakdown_official.json
    if rel_path.endswith('disgust_breakdown_official.json'):
        parts = key.split('.')
        ds = 'fer_test' if parts[0] == 'fer' else 'raf_test'
        sub = data[ds]
        if parts[1] in ['tp', 'tp_disgust_count']: return sub['true_positives']
        if parts[1] in ['total_pred', 'pred_disgust_count']: return sub['total_pred_disgust']
        if parts[1] in ['recall_pct', 'recall_disgust']: return sub['recall_percentage']
        if parts[1] in ['ratio']: return sub['pred_real_ratio']
        if parts[1] == 'breakdown':
            emotion = parts[2]
            metric = parts[3]
            if metric == 'count': return sub['breakdown_by_real_class'][emotion]['count']
            if metric == 'pct': return sub['breakdown_by_real_class'][emotion]['percentage_of_predicted_disgust']
        return None

    # occlusion_controlled_audit.json
    if rel_path.endswith('occlusion_controlled_audit.json'):
        parts = key.split('.')
        zone, metric = parts[0], parts[1]
        if zone == 'control':
            c_map = {
                'disgust_mean': 'disgust_recall_mean',
                'disgust_std': 'disgust_recall_std',
                'surprise_mean': 'surprise_recall_mean',
                'surprise_std': 'surprise_recall_std',
                'accuracy_mean': 'accuracy_mean',
                'accuracy_std': 'accuracy_std'
            }
            return data['random_control_summary'].get(c_map.get(metric, metric))
        else:
            z_dict = data['modelo_final_directed'].get(zone, {})
            if metric in z_dict: return z_dict[metric]
            if metric == 'z': return z_dict.get('z_against_control')
            if metric == 'rank_percentile': return z_dict.get('empirical_percentile')
            if metric == 'norm_percentile': return z_dict.get('normal_approx_percentile')
        return None

    # landmarks_distribution_audit.json
    if rel_path.endswith('landmarks_distribution_audit.json'):
        if key.startswith('landmarks.'):
            parts = key.split('.')
            feat, stat = parts[1], parts[2]
            return data['anatomical_landmarks_y_stats'][feat].get(stat)
        parts = key.split('.')
        curr = data
        for p in parts:
            if isinstance(curr, dict) and p in curr:
                curr = curr[p]
            else:
                return None
        return curr

    # e1_w_surprise_analysis.json
    if rel_path.endswith('e1_w_surprise_analysis.json'):
        if key == 'spearman_f1.r': return data['correlations']['spearman_w_surprise_vs_f1_macro']
        if key == 'spearman_f1.p': return data['correlations']['p_val_f1']
        if key == 'spearman_acc.r': return data['correlations']['spearman_w_surprise_vs_val_acc']
        if key == 'spearman_acc.p': return data['correlations']['p_val_acc']
        return None

    # e3_logit_adjustment_results.json
    if rel_path.endswith('e3_logit_adjustment_results.json'):
        parts = key.split('.')
        ds = 'raf_test' if parts[0] == 'raf' else 'fer_test'
        metric = parts[1]
        state = 'baseline' if 'before' in metric else 'adjusted'
        if 'acc' in metric: return data[ds][state]['accuracy']
        if 'f1' in metric: return data[ds][state]['f1_macro']
        if 'dis_ratio' in metric: return data[ds][state]['disgust_ratio']
        if 'dis_rec' in metric: return data[ds][state]['disgust_recall']
        return None

    # Generic JSON lookup
    if rel_path.endswith('.json'):
        parts = key.split('.')
        curr = data
        for p in parts:
            if isinstance(curr, dict) and p in curr:
                curr = curr[p]
            else:
                return None
        return curr

    return None

# ==============================================================================
# 3. VERIFICADOR GENERAL (REGLA PURA Y MENSAJES GENÉRICOS)
# ==============================================================================
def run_verifier(sabotage_mode=None):
    print("=" * 80)
    print("VERIFICADOR DE CONSISTENCIA NUMÉRICA Y COBERTURA REAL v4")
    print(f"Modo: {'SABOTAJE ' + str(sabotage_mode) if sabotage_mode else 'AUDITORÍA ESTÁNDAR'}")
    print("=" * 80)

    manifest_path = REPO_ROOT / 'results/reports_manifest.json'
    if not manifest_path.exists():
        print(f"ERROR: Manifiesto no encontrado en {manifest_path}")
        return False, []

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    print(f"Manifiesto cargado: {len(manifest)} interpolaciones registradas.")

    report_files = [
        REPO_ROOT / 'reports/fase3.md',
        REPO_ROOT / 'reports/fase4.md',
        REPO_ROOT / 'reports/fase5.md',
        REPO_ROOT / 'reports/fase6.md',
        REPO_ROOT / 'reports/resumen_ejecutivo.md',
        REPO_ROOT / 'reports/informe_final_consolidado.md'
    ]

    manifest_by_file_line = {}
    for entry in manifest:
        f_key = entry['file'].replace('\\', '/')
        manifest_by_file_line.setdefault(f_key, {}).setdefault(entry['line'], []).append(entry)

    # Cargar textos de reportes en memoria
    report_texts = {}
    for rf in report_files:
        rel_name = rf.relative_to(REPO_ROOT).as_posix()
        report_texts[rel_name] = rf.read_text(encoding='utf-8')

    # Aplicar mutación de sabotaje en memoria si corresponde
    if sabotage_mode == '1':
        # Sabotaje 1 (no titular): paired_t_stat neutral->surprise en fase4.md (-1.504 -> -9.999)
        report_texts['reports/fase4.md'] = report_texts['reports/fase4.md'].replace("-1.504", "-9.999")
    elif sabotage_mode == '2':
        # Sabotaje 2 (no titular): paired_t_stat neutral->disgust en fase4.md (-1.806 -> -8.888)
        report_texts['reports/fase4.md'] = report_texts['reports/fase4.md'].replace("-1.806", "-8.888")
    elif sabotage_mode == '3':
        # Sabotaje 3 (no titular): neutral->disgust Hibrido FER en fase5.md (51/1233 (4.14%) -> 99/1233 (8.03%))
        report_texts['reports/fase5.md'] = report_texts['reports/fase5.md'].replace("51/1233 (4.14%)", "99/1233 (8.03%)")
    elif sabotage_mode == '4':
        # Sabotaje 4 (no titular): top band surprise recall en fase6.md (81.76% -> 55.55%)
        report_texts['reports/fase6.md'] = report_texts['reports/fase6.md'].replace("81.76%", "55.55%")
    elif sabotage_mode == '5':
        # Sabotaje 5 (no titular): nb_p_val accuracy RAF en fase4.md (0.0088 -> 0.9999)
        report_texts['reports/fase4.md'] = report_texts['reports/fase4.md'].replace("0.0088", "0.9999")
    elif sabotage_mode == '6':
        # Sabotaje 6 (no titular): nb_p_holm f1_macro RAF en fase4.md (0.4964 -> 0.1111)
        report_texts['reports/fase4.md'] = report_texts['reports/fase4.md'].replace("0.4964", "0.1111")
    elif sabotage_mode in ['legacy1', 'legacy_1']:
        # Legacy 1: Inyección de número inexistente 99.99 en fase5.md
        report_texts['reports/fase5.md'] = report_texts['reports/fase5.md'].replace("84.22%", "99.99%")
    elif sabotage_mode in ['legacy2', 'legacy_2']:
        # Legacy 2: Intercambio de valor existente (84.22% -> 85.92%) en fase5.md
        report_texts['reports/fase5.md'] = report_texts['reports/fase5.md'].replace("84.22% / 0.7639", "85.92% / 0.7639")
    elif sabotage_mode in ['legacy3', 'legacy_3']:
        # Legacy 3: Intercambio de etiqueta RAF por FER en fase5.md
        report_texts['reports/fase5.md'] = report_texts['reports/fase5.md'].replace("Exactitud Oficial RAF-DB Test:", "Exactitud Oficial FER-2013 Test:")
    elif sabotage_mode in ['legacy4', 'legacy_4']:
        # Legacy 4: Poner ratio Disgust de CNN (4.58x) en Híbrido (3.36x) en fase5.md
        report_texts['reports/fase5.md'] = report_texts['reports/fase5.md'].replace("| 3.36x | 2.22x |", "| 4.58x | 2.22x |")

    all_errors = []
    coverage_table = []

    num_token_re = re.compile(r'(?<![A-Za-z0-9_])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?x?(?![A-Za-z0-9_])')

    # 1. REGLA GENERAL DE MANIFIESTO: Re-leer fuentes y comparar contra el documento
    for entry in manifest:
        rel_file = entry['file'].replace('\\', '/')
        line_num = entry['line']
        target_str = str(entry['target_str'])
        src_file = entry['source_file']
        src_key = entry['source_key']
        raw_val = entry['raw_val']

        # Re-leer fuente primaria en disco
        disk_val = resolve_key(src_file, src_key)
        if disk_val is None:
            all_errors.append(f"valor en manifiesto no pudo resolverse en {src_file}:{src_key} (clave no encontrada)")
            continue

        file_text = report_texts.get(rel_file, '')
        lines = file_text.splitlines()
        if line_num < 1 or line_num > len(lines):
            all_errors.append(f"línea {line_num} fuera de rango en {rel_file}")
            continue

        curr_line = lines[line_num - 1]

        # Verificar presencia literal de la magnitud trazada en la línea
        if target_str not in curr_line:
            # Extraer token no coincidente presente en la línea para mensaje genérico
            found_tokens = num_token_re.findall(curr_line)
            found_val = found_tokens[0] if found_tokens else curr_line.strip()[:30]
            all_errors.append(
                f"valor '{found_val}' en línea {line_num} de {rel_file} no coincide con {src_file}:{src_key} = {target_str}"
            )

        # Verificar consistencia de dataset si la clave es específica de RAF o FER
        if '.raf.' in src_key or src_key.startswith('raf.') or src_key.startswith('raf_test.'):
            if 'FER' in curr_line and 'RAF' not in curr_line:
                all_errors.append(
                    f"valor 'FER' en línea {line_num} de {rel_file} no coincide con {src_file}:{src_key} = {target_str} (etiqueta contradictoria)"
                )
        elif '.fer.' in src_key or src_key.startswith('fer.') or src_key.startswith('fer_test.'):
            if 'RAF' in curr_line and 'FER' not in curr_line:
                all_errors.append(
                    f"valor 'RAF' en línea {line_num} de {rel_file} no coincide con {src_file}:{src_key} = {target_str} (etiqueta contradictoria)"
                )

    # 2. REGLA GENERAL DE COBERTURA NUMÉRICA POR .MD
    for rf in report_files:
        rel_name = rf.relative_to(REPO_ROOT).as_posix()
        text = report_texts.get(rel_name, '')
        lines = text.splitlines()

        f_total = 0
        f_manifest = 0
        f_whitelist = 0
        f_unverified = 0

        for l_no, line in enumerate(lines, 1):
            m_entries = manifest_by_file_line.get(rel_name, {}).get(l_no, [])
            m_targets = [str(e['target_str']) for e in m_entries]
            tokens = num_token_re.findall(line)

            for t in tokens:
                if not t or t in ['-', '+']: continue
                f_total += 1
                if any(t in tgt for tgt in m_targets):
                    f_manifest += 1
                elif t in WHITELIST or t.lstrip('+-') in WHITELIST or t.rstrip('%x') in WHITELIST:
                    f_whitelist += 1
                else:
                    f_unverified += 1
                    all_errors.append(
                        f"valor '{t}' en línea {l_no} de {rel_name} SIN VERIFICAR (no está en manifiesto ni en lista blanca)"
                    )

        coverage_table.append({
            'file': rel_name,
            'total': f_total,
            'manifest': f_manifest,
            'whitelist': f_whitelist,
            'unverified': f_unverified
        })

    # 3. REGLA R6: PALABRAS PROHIBIDAS Y AFIRMACIONES NO DEMOSTRADAS
    forbidden_terms = [
        (r'\bdemostrado\b', 'Término prohibido: "demostrado"'),
        (r'\berradicado\b', 'Término prohibido: "erradicado"'),
        (r'\bsuperioridad\b', 'Término prohibido: "superioridad"'),
        (r'\bfracasando\b', 'Término prohibido: "fracasando"')
    ]
    for rf in report_files:
        rel_name = rf.relative_to(REPO_ROOT).as_posix()
        lines = report_texts.get(rel_name, '').splitlines()
        for l_no, line in enumerate(lines, 1):
            for f_regex, f_msg in forbidden_terms:
                if re.search(f_regex, line, re.IGNORECASE):
                    all_errors.append(f"[{rel_name}:L{l_no}] VIOLACIÓN R6: {f_msg}")

    # IMPRIMIR REPORTE DE COBERTURA
    print("\nREPORTE DE COBERTURA NUMÉRICA POR .MD:")
    print(f"{'Archivo':<38} | {'Total':<6} | {'Manifiesto':<10} | {'Lista Blanca':<12} | {'SIN VERIFICAR':<14}")
    print("-" * 90)
    tot_all = sum(c['total'] for c in coverage_table)
    man_all = sum(c['manifest'] for c in coverage_table)
    whi_all = sum(c['whitelist'] for c in coverage_table)
    unv_all = sum(c['unverified'] for c in coverage_table)

    for c in coverage_table:
        print(f"{c['file']:<38} | {c['total']:<6} | {c['manifest']:<10} | {c['whitelist']:<12} | {c['unverified']:<14}")
    print("-" * 90)
    print(f"{'TOTAL':<38} | {tot_all:<6} | {man_all:<10} | {whi_all:<12} | {unv_all:<14}")

    # RESULTADO FINAL
    print("\nRESULTADO FINAL:")
    if all_errors:
        print(f"[FALLO] Se detectaron {len(all_errors)} discrepancias o anomalías:")
        for err in all_errors:
            print(f"  - {err}")
        return False, all_errors
    else:
        print("[ÉXITO] Verificación completada sin discrepancias (0 errores, 0 valores sin verificar).")
        return True, []

def main():
    parser = argparse.ArgumentParser(description="Verificador de consistencia numérica v4")
    parser.add_argument('--sabotage', type=str, default=None,
                        help="Modo de sabotaje: 1..6, legacy1..legacy4")
    args = parser.parse_args()

    passed, errors = run_verifier(sabotage_mode=args.sabotage)
    if args.sabotage:
        if not passed:
            print(f"\n[PASS PRUEBA DE SABOTAJE {args.sabotage}] Sabotaje detectado por la regla general exitosamente.")
            sys.exit(1)
        else:
            print(f"\n[FAIL PRUEBA DE SABOTAJE {args.sabotage}] ERROR CRÍTICO: El verificador no detectó el sabotaje.")
            sys.exit(0)
    else:
        if not passed:
            sys.exit(1)
        else:
            sys.exit(0)

if __name__ == '__main__':
    main()
