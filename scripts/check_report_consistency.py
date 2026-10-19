import os
import json
import re
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, log_loss
from sklearn.preprocessing import label_binarize

def extract_summary_table(content, section_start, section_end):
    start_pos = content.find(section_start)
    if start_pos == -1:
        return {}
    end_pos = content.find(section_end, start_pos)
    table_text = content[start_pos:] if end_pos == -1 else content[start_pos:end_pos]
        
    table_data = {}
    for line in table_text.splitlines():
        line_str = line.strip()
        if not line_str.startswith('|') or 'Modelo' in line_str or ':---' in line_str:
            continue
        parts = [p.strip() for p in line_str.split('|')[1:-1]]
        if len(parts) >= 6:
            m = parts[0]
            s = parts[1]
            try:
                acc_val = float(parts[2])
                bal_acc_val = float(parts[3])
                f1_val = float(parts[4])
                auc_val = float(parts[5])
                table_data[(m, s)] = {
                    'accuracy': acc_val,
                    'balanced_accuracy': bal_acc_val,
                    'f1_macro': f1_val,
                    'roc_auc_macro': auc_val
                }
            except ValueError:
                pass
    return table_data

def extract_confidence_table(content, section_start, section_end):
    start_pos = content.find(section_start)
    if start_pos == -1:
        return {}
    end_pos = content.find(section_end, start_pos)
    table_text = content[start_pos:] if end_pos == -1 else content[start_pos:end_pos]
        
    table_data = {}
    for line in table_text.splitlines():
        line_str = line.strip()
        if not line_str.startswith('|') or 'Modelo' in line_str or ':---' in line_str:
            continue
        parts = [p.strip() for p in line_str.split('|')[1:-1]]
        if len(parts) >= 6:
            m = parts[0]
            s = parts[1]
            try:
                acc_val = float(parts[2])
                conf_val = float(parts[3])
                gap_val = float(parts[4])
                ece_val = float(parts[5])
                ll_val = float(parts[6])
                table_data[(m, s)] = {
                    'accuracy': acc_val,
                    'mean_confidence': conf_val,
                    'signed_gap': gap_val,
                    'ece': ece_val,
                    'log_loss': ll_val
                }
            except ValueError:
                pass
    return table_data

def extract_gaps_table(content, section_start, section_end):
    start_pos = content.find(section_start)
    if start_pos == -1:
        return {}
    end_pos = content.find(section_end, start_pos)
    table_text = content[start_pos:] if end_pos == -1 else content[start_pos:end_pos]
        
    table_data = {}
    for line in table_text.splitlines():
        line_str = line.strip()
        if not line_str.startswith('|') or 'Modelo' in line_str or ':---' in line_str:
            continue
        parts = [p.strip() for p in line_str.split('|')[1:-1]]
        if len(parts) >= 7:
            m = parts[0]
            comp = parts[2]
            try:
                d_acc = float(parts[3])
                d_f1 = float(parts[4])
                d_auc = float(parts[5])
                d_ll = float(parts[6])
                table_data[(m, comp)] = {
                    'delta_acc': d_acc,
                    'delta_f1': d_f1,
                    'delta_auc': d_auc,
                    'delta_ll': d_ll
                }
            except ValueError:
                pass
    return table_data

def check_consistency():
    models = ['V1', 'V2', 'Optuna2']
    MODEL_DISPLAY = {'V1': 'V1', 'V2': 'V2', 'Optuna2': 'Optuna-E1-T2'}
    splits = ['Train', 'Val', 'Test-RAF', 'Test-FER']
    
    user_references_bal_acc = {
        'V1': {'Train': 0.7258, 'Val': 0.6108},
        'V2': {'Train': 0.8889, 'Val': 0.6923, 'Test-RAF': 0.6761, 'Test-FER': 0.4320},
        'Optuna2': {'Train': 0.6232, 'Val': 0.5541, 'Test-RAF': 0.5700, 'Test-FER': 0.3561}
    }
    
    tol = 1e-6
    all_ok = True
    
    print("=" * 95)
    print("SCRIPT DE CONSISTENCIA AMPLIADO: .NPZ VS .JSON, TABLAS .MD Y CITAS EN PROSA")
    print("=" * 95)
    
    # 1. Recalculate metrics from .npz and compare with .json
    print(f"\n1. VERIFICACION: .NPZ (sklearn) vs results/metrics/*.json (Tolerancia: {tol:.1e})")
    print(f"{'Modelo':8s} {'Split':10s} | {'Metrica':17s} | {'NPZ (recalc)':12s} | {'JSON':12s} | {'Diff':10s} | {'Status'}")
    print("-" * 85)
    
    npz_metrics = {}
    
    for m in models:
        npz_metrics[m] = {}
        for s in splits:
            npz_path = f'results/preds/{m}_{s}.npz'
            json_path = f'results/metrics/{m}_{s}.json'
            
            data = np.load(npz_path)
            y_true = data['y_true']
            y_pred = data['y_pred']
            probs = data['probs']
            
            with open(json_path, 'r', encoding='utf-8') as f:
                j = json.load(f)
                
            acc_npz = accuracy_score(y_true, y_pred)
            bal_acc_npz = balanced_accuracy_score(y_true, y_pred)
            f1_mac_npz = f1_score(y_true, y_pred, average='macro', zero_division=0)
            
            labels_bin = label_binarize(y_true, classes=range(7))
            auc_mac_npz = roc_auc_score(labels_bin, probs, average='macro', multi_class='ovr')
            ll_npz = log_loss(y_true, probs)
            
            # Confidence and ECE
            conf = np.max(probs, axis=1)
            mean_conf = float(np.mean(conf))
            signed_gap = mean_conf - acc_npz
            
            pred = np.argmax(probs, axis=1)
            accuracies = (pred == y_true)
            bins = np.linspace(0, 1, 16)
            ece = 0.0
            for b0, b1 in zip(bins[:-1], bins[1:]):
                mask = (conf > b0) & (conf <= b1)
                if mask.any():
                    ece += np.abs(conf[mask].mean() - accuracies[mask].mean()) * mask.mean()
            
            npz_metrics[m][s] = {
                'accuracy': acc_npz,
                'balanced_accuracy': bal_acc_npz,
                'f1_macro': f1_mac_npz,
                'roc_auc_macro': auc_mac_npz,
                'log_loss': ll_npz,
                'mean_confidence': mean_conf,
                'signed_gap': signed_gap,
                'ece': ece
            }
            
            checks = [
                ('accuracy', acc_npz, j['accuracy']),
                ('balanced_accuracy', bal_acc_npz, j['balanced_accuracy']),
                ('f1_macro', f1_mac_npz, j['f1']['macro']),
                ('roc_auc_macro', auc_mac_npz, j['roc_auc_ovr']['macro']),
            ]
            
            for metric_name, val_npz, val_json in checks:
                diff = abs(val_npz - val_json)
                status = "PASS" if diff < tol else f"FAIL ({diff:.2e})"
                if diff >= tol:
                    all_ok = False
                print(f"{m:8s} {s:10s} | {metric_name:17s} | {val_npz:12.6f} | {val_json:12.6f} | {diff:10.2e} | {status}")

    # 2. Compare Summary Table in Markdown
    print(f"\n2. VERIFICACION: TABLA DE RENDIMIENTO GLOBAL (.MD vs .NPZ) (Tolerancia: 1e-4)")
    print(f"{'Archivo MD':30s} | {'Modelo':8s} {'Split':10s} | {'Metrica':17s} | {'NPZ (.4f)':10s} | {'MD':10s} | {'Diff':10s} | {'Status'}")
    print("-" * 115)
    
    md_configs = [
        ('reports/fase1.md', '### A. Rendimiento Global por Modelo y Partición', '### B. Calibración y Confianza'),
        ('reports/fase1_metrics_report.md', '## 1. Resumen de Rendimiento Global por Modelo y Partición', '## 2. Calibración y Confianza')
    ]
    
    for md_path, sec_start, sec_end in md_configs:
        if not os.path.exists(md_path):
            print(f"ERROR: Archivo {md_path} no encontrado.")
            all_ok = False
            continue
        with open(md_path, 'r', encoding='utf-8') as f:
            content = f.read()
        table_dict = extract_summary_table(content, sec_start, sec_end)
        
        for m in models:
            m_disp = MODEL_DISPLAY.get(m, m)
            for s in splits:
                key = (m_disp, s)
                if key not in table_dict:
                    print(f"FAIL: No se encontro celda para {m_disp} {s} en {md_path}")
                    all_ok = False
                    continue
                vals_md = table_dict[key]
                vals_npz = npz_metrics[m][s]
                
                for met in ['accuracy', 'balanced_accuracy', 'f1_macro', 'roc_auc_macro']:
                    val_n = vals_npz[met]
                    val_m = vals_md[met]
                    diff = abs(round(val_n, 4) - val_m)
                    status = "PASS" if diff <= 1e-4 else f"FAIL ({diff:.2e})"
                    if diff > 1e-4:
                        all_ok = False
                    print(f"{md_path:30s} | {m_disp:12s} {s:10s} | {met:17s} | {val_n:10.4f} | {val_m:10.4f} | {diff:10.2e} | {status}")

    # 3. Compare Confidence and Calibration Table in Markdown
    print(f"\n3. VERIFICACION: TABLA DE CALIBRACION Y CONFIANZA (.MD vs .NPZ) (Tolerancia: 1e-4)")
    print(f"{'Archivo MD':30s} | {'Modelo':8s} {'Split':10s} | {'Metrica':17s} | {'NPZ (.4f)':10s} | {'MD':10s} | {'Diff':10s} | {'Status'}")
    print("-" * 115)
    
    conf_configs = [
        ('reports/fase1.md', '### B. Calibración y Confianza', '### C. Rendimiento Global Extendido'),
        ('reports/fase1_metrics_report.md', '## 2. Calibración y Confianza', '## 3. Rendimiento Global Extendido')
    ]
    for md_path, sec_start, sec_end in conf_configs:
        with open(md_path, 'r', encoding='utf-8') as f:
            content = f.read()
        conf_dict = extract_confidence_table(content, sec_start, sec_end)
        for m in models:
            m_disp = MODEL_DISPLAY.get(m, m)
            for s in splits:
                key = (m_disp, s)
                if key not in conf_dict:
                    print(f"FAIL: Falta celda de calibracion para {m_disp} {s} en {md_path}")
                    all_ok = False
                    continue
                vals_md = conf_dict[key]
                vals_npz = npz_metrics[m][s]
                for met in ['accuracy', 'mean_confidence', 'signed_gap', 'ece', 'log_loss']:
                    val_n = vals_npz[met]
                    val_m = vals_md[met]
                    diff = abs(round(val_n, 4) - val_m)
                    status = "PASS" if diff <= 1e-4 else f"FAIL ({diff:.2e})"
                    if diff > 1e-4:
                        all_ok = False
                    print(f"{md_path:30s} | {m_disp:12s} {s:10s} | {met:17s} | {val_n:10.4f} | {val_m:10.4f} | {diff:10.2e} | {status}")

    # 4. Compare Gaps Table in Markdown (Unrounded deltas check)
    print(f"\n4. VERIFICACION: TABLA DE BRECHAS (.MD vs RESTA NO REDONDEADA) (Tolerancia: 1e-4)")
    print(f"{'Archivo MD':30s} | {'Modelo':8s} {'Comparacion':20s} | {'Metrica':12s} | {'Exact (.4f)':12s} | {'MD':10s} | {'Diff':10s} | {'Status'}")
    print("-" * 125)
    
    gap_configs = [
        ('reports/fase1.md', '## 1.4 Brechas de Sobreajuste', '## 1.5 Tablas de Rendimiento Global'),
        ('reports/fase1_metrics_report.md', '## 8. Brechas de Generalización', '## 9. Matrices de Confusión')
    ]
    for md_path, sec_start, sec_end in gap_configs:
        with open(md_path, 'r', encoding='utf-8') as f:
            content = f.read()
        gaps_dict = extract_gaps_table(content, sec_start, sec_end)
        
        for m in models:
            m_disp = MODEL_DISPLAY.get(m, m)
            tr = npz_metrics[m]['Train']
            val = npz_metrics[m]['Val']
            raf = npz_metrics[m]['Test-RAF']
            fer = npz_metrics[m]['Test-FER']
            
            comparisons = [
                ('Train - Val', tr, val),
                ('Train - Test-RAF', tr, raf),
                ('Train - Test-FER', tr, fer),
                ('Test-RAF - Test-FER', raf, fer)
            ]
            for comp_name, p1, p2 in comparisons:
                key = (m_disp, comp_name)
                if key not in gaps_dict:
                    print(f"FAIL: Falta brecha {key} en {md_path}")
                    all_ok = False
                    continue
                vals_md = gaps_dict[key]
                exact_deltas = {
                    'delta_acc': p1['accuracy'] - p2['accuracy'],
                    'delta_f1': p1['f1_macro'] - p2['f1_macro'],
                    'delta_auc': p1['roc_auc_macro'] - p2['roc_auc_macro'],
                    'delta_ll': p1['log_loss'] - p2['log_loss']
                }
                for met, exact_val in exact_deltas.items():
                    val_m = vals_md[met]
                    diff = abs(round(exact_val, 4) - val_m)
                    status = "PASS" if diff <= 1e-4 else f"FAIL ({diff:.2e})"
                    if diff > 1e-4:
                        all_ok = False
                    print(f"{md_path:30s} | {m:8s} {comp_name:20s} | {met:12s} | {exact_val:12.4f} | {val_m:10.4f} | {diff:10.2e} | {status}")

    # 5. Check Prose Numbers in reports/fase1.md
    print(f"\n5. VERIFICACION: NUMEROS CITADOS EN PROSA (SECCIONES 1.5-B Y 1.9 EN reports/fase1.md)")
    with open('reports/fase1.md', 'r', encoding='utf-8') as f:
        prose_content = f.read()
        
    prose_checks = [
        ("V2 FER Confianza Media", f"{npz_metrics['V2']['Test-FER']['mean_confidence']:.4f}", r"confianza media de (0\.\d{4}) frente a una exactitud de"),
        ("V2 FER Accuracy", f"{npz_metrics['V2']['Test-FER']['accuracy']:.4f}", r"frente a una exactitud de (0\.\d{4}), generando"),
        ("V2 FER Brecha Firmada", f"{npz_metrics['V2']['Test-FER']['signed_gap']:+.4f}", r"brecha firmada positiva de (\+\d\.\d{4}) con ECE"),
        ("V2 FER ECE", f"{npz_metrics['V2']['Test-FER']['ece']:.4f}", r"con ECE de (0\.\d{4}), lo que evidencia"),
        ("Optuna2 Train Brecha Firmada", f"{npz_metrics['Optuna2']['Train']['signed_gap']:+.4f}", r"brechas de (-\d\.\d{4}) y \+\d\.\d{4}"),
        ("Optuna2 Val Brecha Firmada", f"{npz_metrics['Optuna2']['Val']['signed_gap']:+.4f}", r"brechas de -\d\.\d{4} y (\+\d\.\d{4})"),
        ("V2 Train-Val Gap", f"{npz_metrics['V2']['Train']['accuracy'] - npz_metrics['V2']['Val']['accuracy']:.4f}", r"\|\s+V2\s+\|\s+Sobreajuste \(Val\)\s+\|\s+Train - Val\s+\|\s+(0\.\d{4})"),
        ("Optuna2 Test-RAF Brecha Firmada", f"{npz_metrics['Optuna2']['Test-RAF']['signed_gap']:+.4f}", r"brecha firmada (\+\d\.\d{4})\) y la menor brecha"),
        ("Optuna2 Test-RAF ECE", f"{npz_metrics['Optuna2']['Test-RAF']['ece']:.4f}", r"ECE = (0\.\d{4}), brecha firmada \+\d\.\d{4}"),
    ]
    
    for label, expected_val, pattern in prose_checks:
        match = re.search(pattern, prose_content)
        if match:
            found_val = match.group(1)
            diff = 0.0 if found_val == expected_val else 1.0
            status = "PASS" if diff == 0.0 else f"FAIL (found {found_val} vs expected {expected_val})"
            if diff != 0.0:
                all_ok = False
            print(f"{label:35s} | Expected: {expected_val:10s} | Found in Prose: {found_val:10s} | {status}")
        else:
            print(f"FAIL: Pattern not matched for {label}")
            all_ok = False

    # 6. Compare with Consolidated references
    print(f"\n6. COMPARACION CON VALORES DE REFERENCIA DEL CONSOLIDADO (BALANCED ACCURACY)")
    print(f"{'Modelo':8s} {'Split':10s} | {'NPZ (4 dec)':12s} | {'Ref consolidado':16s} | {'Diff':10s} | {'Evaluacion'}")
    print("-" * 79)
    for m in models:
        for s, ref in user_references_bal_acc.get(m, {}).items():
            npz_val = npz_metrics[m][s]['balanced_accuracy']
            diff = abs(npz_val - ref)
            eval_str = "EXACT MATCH (<=0.0001)" if diff <= 1e-4 else f"DELTA ({diff:.4f})"
            print(f"{m:8s} {s:10s} | {npz_val:12.4f} | {ref:16.4f} | {diff:10.4f} | {eval_str}")

    print("=" * 95)
    print(f"RESULTADO FINAL: {'TODAS LAS PRUEBAS PASARON SATISFACTORIAMENTE (PASS)' if all_ok else 'HAY DISCREPANCIAS DETECTADAS'}")
    print("=" * 95)
    return all_ok

if __name__ == '__main__':
    check_consistency()
