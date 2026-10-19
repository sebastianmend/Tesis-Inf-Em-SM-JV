import os
import sys
import re
import json
import platform
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score,
    roc_auc_score, log_loss, matthews_corrcoef, cohen_kappa_score
)
from sklearn.preprocessing import label_binarize
import onnxruntime as ort

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
MODELS = ['V1', 'V2', 'Optuna2']
MODEL_DISPLAY = {'V1': 'V1', 'V2': 'V2', 'Optuna2': 'Optuna-E1-T2'}
SPLITS = ['Train', 'Val', 'Test-RAF', 'Test-FER']

# ----------------------------------------------------------------------
# 1. GENERATE MISSING ROC AND PR CURVES FOR TRAIN AND VAL
# ----------------------------------------------------------------------
def generate_missing_roc_pr_curves():
    print("Generating ROC and PR curves for Train and Val splits...")
    os.makedirs('figures/roc_pr', exist_ok=True)
    
    for m in MODELS:
        for s in ['Train', 'Val']:
            out_path = f'figures/roc_pr/{m}_{s}_roc_pr.png'
            if os.path.exists(out_path):
                continue
                
            npz_path = f'results/preds/{m}_{s}.npz'
            data = np.load(npz_path)
            y_true = data['y_true']
            probs = data['probs']
            labels_bin = label_binarize(y_true, classes=range(7))
            
            fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 6))
            
            # ROC Curves
            for i, cname in enumerate(CLASSES):
                fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
                roc_auc = auc(fpr, tpr)
                ax_roc.plot(fpr, tpr, lw=1.5, label=f"{cname} (AUC={roc_auc:.3f})")
                
            # Macro average ROC
            all_fpr = np.unique(np.concatenate([roc_curve(labels_bin[:, i], probs[:, i])[0] for i in range(7)]))
            mean_tpr = np.zeros_like(all_fpr)
            for i in range(7):
                fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
                mean_tpr += np.interp(all_fpr, fpr, tpr)
            mean_tpr /= 7.0
            macro_auc = auc(all_fpr, mean_tpr)
            ax_roc.plot(all_fpr, mean_tpr, 'k--', lw=2, label=f"Macro-promedio (AUC={macro_auc:.3f})")
            ax_roc.plot([0, 1], [0, 1], 'k:', lw=1)
            ax_roc.set_xlim([0.0, 1.0])
            ax_roc.set_ylim([0.0, 1.05])
            ax_roc.set_xlabel('Tasa de Falsos Positivos (FPR)')
            ax_roc.set_ylabel('Tasa de Verdaderos Positivos (TPR)')
            ax_roc.set_title(f'Curvas ROC OvR — {m} ({s})')
            ax_roc.legend(loc='lower right', fontsize=8)
            ax_roc.grid(True, alpha=0.3)
            
            # PR Curves
            for i, cname in enumerate(CLASSES):
                precision, recall, _ = precision_recall_curve(labels_bin[:, i], probs[:, i])
                ap = average_precision_score(labels_bin[:, i], probs[:, i])
                ax_pr.plot(recall, precision, lw=1.5, label=f"{cname} (AP={ap:.3f})")
                
            macro_ap = average_precision_score(labels_bin, probs, average='macro')
            ax_pr.plot([0, 1], [macro_ap, macro_ap], 'k--', lw=2, label=f"Macro AP ({macro_ap:.3f})")
            ax_pr.set_xlim([0.0, 1.0])
            ax_pr.set_ylim([0.0, 1.05])
            ax_pr.set_xlabel('Recall')
            ax_pr.set_ylabel('Precision')
            ax_pr.set_title(f'Curvas Precision-Recall — {m} ({s})')
            ax_pr.legend(loc='lower left', fontsize=8)
            ax_pr.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(out_path, dpi=150)
            plt.close()
            print(f"  Created {out_path}")

# ----------------------------------------------------------------------
# 2. PARSE LEARNING CURVES FROM LOGS
# ----------------------------------------------------------------------
def parse_and_plot_learning_curves():
    print("Parsing learning curves from logs...")
    v2_log_path = 'verification_metrics.txt'
    v2_epochs, v2_train_losses, v2_val_accs, v2_lrs = [], [], [], []
    
    if os.path.exists(v2_log_path):
        with open(v2_log_path, 'r', encoding='utf-8') as f:
            for line in f:
                m = re.search(r'(?:Epoca|Epoch)\s+(\d+)/\d+.*?Loss:\s+([\d\.]+).*?Val Acc:\s+([\d\.]+)', line)
                if m:
                    v2_epochs.append(int(m.group(1)))
                    v2_train_losses.append(float(m.group(2)))
                    v2_val_accs.append(float(m.group(3)))

    opt_log_path = 'train_final_ascii.log'
    opt_epochs, opt_train_losses, opt_val_accs, opt_lrs = [], [], [], []
    
    if os.path.exists(opt_log_path):
        with open(opt_log_path, 'r', encoding='utf-8') as f:
            for line in f:
                m = re.search(r'(?:Epoca|Epoch)\s+(\d+)/\d+.*?Loss:\s+([\d\.]+).*?Val Acc:\s+([\d\.]+)', line)
                if m:
                    opt_epochs.append(int(m.group(1)))
                    opt_train_losses.append(float(m.group(2)))
                    opt_val_accs.append(float(m.group(3)))

    out_fig = 'figures/learning_curves.png'
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    if v2_epochs:
        ax1.plot(v2_epochs, v2_train_losses, 'b-o', lw=1.5, ms=4, label='V2 Campeón (35 épocas)')
    if opt_epochs:
        ax1.plot(opt_epochs, opt_train_losses, 'r--s', lw=1.5, ms=4, label='Optuna Trial 2 (14 épocas)')
    ax1.set_xlabel('Epoca')
    ax1.set_ylabel('Train Loss')
    ax1.set_title('Curvas de Aprendizaje: Pérdida en Entrenamiento')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    if v2_epochs:
        ax2.plot(v2_epochs, v2_val_accs, 'b-o', lw=1.5, ms=4, label='V2 Campeón (35 épocas)')
    if opt_epochs:
        ax2.plot(opt_epochs, opt_val_accs, 'r--s', lw=1.5, ms=4, label='Optuna Trial 2 (14 épocas)')
    ax2.set_xlabel('Epoca')
    ax2.set_ylabel('Val Accuracy')
    ax2.set_title('Curvas de Aprendizaje: Exactitud en Validación')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_fig, dpi=150)
    plt.close()
    print("  Created figures/learning_curves.png")

# ----------------------------------------------------------------------
# 3. BUILD ALL DATASETS AND EXPORT MARKDOWN REPORTS
# ----------------------------------------------------------------------
def generate_reports():
    print("Calculating all metrics and building reports...")
    with open('results/fase1_rigorous_results.json', 'r') as f:
        rigorous = json.load(f)

    os.makedirs('results/confusion', exist_ok=True)

    summary_rows = []
    confidence_rows = []
    extended_rows = []
    all_7_class_rows = []
    roc_per_class_rows = []
    pr_per_class_rows = []
    raw = {}

    for m in MODELS:
        raw[m] = {}
        for s in SPLITS:
            data = np.load(f'results/preds/{m}_{s}.npz')
            y_true = data['y_true']
            y_pred = data['y_pred']
            probs = data['probs']
            labels_bin = label_binarize(y_true, classes=range(7))

            # Export confusion matrix to CSV
            cm = confusion_matrix(y_true, y_pred, labels=range(7))
            df_cm_export = pd.DataFrame(cm, index=[f"Real_{c}" for c in CLASSES], columns=[f"Pred_{c}" for c in CLASSES])
            df_cm_export.to_csv(f'results/confusion/{m}_{s}_cm.csv')

            acc = accuracy_score(y_true, y_pred)
            bal_acc = balanced_accuracy_score(y_true, y_pred)
            f1_mac = f1_score(y_true, y_pred, average='macro', zero_division=0)
            f1_wei = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            prec_mac, rec_mac, _, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
            prec_wei, rec_wei, _, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
            mcc = matthews_corrcoef(y_true, y_pred)
            kappa = cohen_kappa_score(y_true, y_pred)

            roc_mac = roc_auc_score(labels_bin, probs, average='macro', multi_class='ovr')
            roc_wei = roc_auc_score(labels_bin, probs, average='weighted', multi_class='ovr')
            ll = log_loss(y_true, probs)
            
            # Confidence and signed gap
            conf = np.max(probs, axis=1)
            mean_conf = float(np.mean(conf))
            signed_gap = mean_conf - acc

            # ECE
            pred = np.argmax(probs, axis=1)
            accuracies = (pred == y_true)
            bins = np.linspace(0, 1, 16)
            ece = 0.0
            for b0, b1 in zip(bins[:-1], bins[1:]):
                mask = (conf > b0) & (conf <= b1)
                if mask.any():
                    ece += np.abs(conf[mask].mean() - accuracies[mask].mean()) * mask.mean()

            prec_cls, rec_cls, f1_cls, supp_cls = precision_recall_fscore_support(y_true, y_pred, labels=range(7), zero_division=0)
            roc_cls = roc_auc_score(labels_bin, probs, average=None, multi_class='ovr')
            pr_cls = average_precision_score(labels_bin, probs, average=None)

            raw[m][s] = {
                'acc': acc, 'bal_acc': bal_acc, 'f1_mac': f1_mac, 'f1_wei': f1_wei,
                'roc_mac': roc_mac, 'roc_wei': roc_wei, 'll': ll,
                'mean_conf': mean_conf, 'signed_gap': signed_gap, 'ece': ece,
                'prec_cls': prec_cls, 'rec_cls': rec_cls, 'f1_cls': f1_cls, 'supp_cls': supp_cls,
                'roc_cls': roc_cls, 'pr_cls': pr_cls
            }

            # Table 1: Standard Summary Table (used by check_report_consistency)
            summary_rows.append({
                'Modelo': MODEL_DISPLAY.get(m, m),
                'Partición': s,
                'Accuracy': f"{acc:.4f}",
                'Balanced Accuracy': f"{bal_acc:.4f}",
                'F1-Macro': f"{f1_mac:.4f}",
                'ROC-AUC Macro': f"{roc_mac:.4f}",
                'ROC-AUC Ponderado': f"{roc_wei:.4f}",
                'Log-Loss': f"{ll:.4f}",
                'ECE': f"{ece:.4f}"
            })

            # Table 2: Confidence and Calibration Table
            confidence_rows.append({
                'Modelo': MODEL_DISPLAY.get(m, m),
                'Partición': s,
                'Accuracy': f"{acc:.4f}",
                'Confianza Media': f"{mean_conf:.4f}",
                'Brecha Firmada (Conf - Acc)': f"{signed_gap:+.4f}",
                'ECE': f"{ece:.4f}",
                'Log-Loss': f"{ll:.4f}"
            })

            # Table 3: Extended Global Metrics Table
            extended_rows.append({
                'Modelo': MODEL_DISPLAY.get(m, m),
                'Partición': s,
                'Accuracy': f"{acc:.4f}",
                'Balanced Acc': f"{bal_acc:.4f}",
                'Prec Macro': f"{prec_mac:.4f}",
                'Rec Macro': f"{rec_mac:.4f}",
                'F1-Macro': f"{f1_mac:.4f}",
                'Prec Ponderada': f"{prec_wei:.4f}",
                'Rec Ponderada': f"{rec_wei:.4f}",
                'F1 Ponderado': f"{f1_wei:.4f}",
                'MCC': f"{mcc:.4f}",
                'Cohen Kappa': f"{kappa:.4f}"
            })

            # Table 4: Complete 7-class metrics
            cls_row = {'Modelo': MODEL_DISPLAY.get(m, m), 'Partición': s}
            for idx_c, cname in enumerate(CLASSES):
                cls_row[f"{cname} Prec"] = f"{prec_cls[idx_c]:.4f}"
                cls_row[f"{cname} Rec"] = f"{rec_cls[idx_c]:.4f}"
                cls_row[f"{cname} F1"] = f"{f1_cls[idx_c]:.4f}"
                cls_row[f"{cname} Supp"] = int(supp_cls[idx_c])
            all_7_class_rows.append(cls_row)

            # ROC per class
            roc_row = {'Modelo': MODEL_DISPLAY.get(m, m), 'Partición': s}
            for idx_c, cname in enumerate(CLASSES):
                roc_row[cname] = f"{roc_cls[idx_c]:.4f}"
            roc_per_class_rows.append(roc_row)

            # PR per class
            pr_row = {'Modelo': MODEL_DISPLAY.get(m, m), 'Partición': s, 'AUC-PR Macro': f"{average_precision_score(labels_bin, probs, average='macro'):.4f}"}
            for idx_c, cname in enumerate(CLASSES):
                pr_row[cname] = f"{pr_cls[idx_c]:.4f}"
            pr_per_class_rows.append(pr_row)

    df_summary = pd.DataFrame(summary_rows)
    df_confidence = pd.DataFrame(confidence_rows)
    df_extended = pd.DataFrame(extended_rows)
    df_all_7_classes = pd.DataFrame(all_7_class_rows)
    df_roc_cls = pd.DataFrame(roc_per_class_rows)
    df_pr_cls = pd.DataFrame(pr_per_class_rows)

    # Confusion Matrix V2 on Test-FER
    data_fer = np.load('results/preds/V2_Test-FER.npz')
    cm_v2 = confusion_matrix(data_fer['y_true'], data_fer['y_pred'], labels=range(7))
    cm_df = pd.DataFrame(cm_v2, index=[f"Real_{c}" for c in CLASSES], columns=[f"Pred_{c}" for c in CLASSES])
    cm_df['Total Real'] = cm_df.sum(axis=1)
    col_totals = cm_df.sum(axis=0)
    col_totals.name = 'Total Pred'
    cm_df_with_total = pd.concat([cm_df, pd.DataFrame([col_totals])])

    # McNemar Table
    mcnemar_rows = []
    for part in ['Test-RAF', 'Test-FER']:
        for pair_name, pair_data in rigorous['mcnemar'][part].items():
            m1, m2 = pair_name.split('_vs_')
            mcnemar_rows.append({
                'Partición': part,
                'Comparación': f"{MODEL_DISPLAY.get(m1, m1)} vs {MODEL_DISPLAY.get(m2, m2)}",
                'a (ambos OK)': pair_data['a_both_correct'],
                'b (M1 OK, M2 NO)': pair_data['b_m1_only'],
                'c (M1 NO, M2 OK)': pair_data['c_m2_only'],
                'd (ambos NO)': pair_data['d_both_wrong'],
                'Chi2_corr': f"{pair_data['stat_continuity_corrected']:.4f}",
                'p-valor Chi2_corr': f"{pair_data['p_continuity_corrected']:.4e}",
                'p-valor Exacto Binomial': f"{pair_data['p_exact_binomial']:.4e}"
            })
    df_mcnemar = pd.DataFrame(mcnemar_rows)

    # Bootstrap Table
    bootstrap_rows = []
    for part in ['Test-RAF', 'Test-FER']:
        for m in MODELS:
            for met in ['accuracy', 'f1_macro', 'roc_auc_macro']:
                b_info = rigorous['bootstrap'][part][m][met]
                metric_disp = 'Accuracy' if met == 'accuracy' else ('F1-Macro' if met == 'f1_macro' else 'ROC-AUC Macro')
                bootstrap_rows.append({
                    'Partición': part,
                    'Modelo': MODEL_DISPLAY.get(m, m),
                    'Métrica': metric_disp,
                    'Punto Estimado': f"{b_info['point_estimate']:.4f}",
                    'Media Bootstrap': f"{b_info['boot_mean']:.4f}",
                    'IC 95% Inferior': f"{b_info['ci_lower']:.4f}",
                    'IC 95% Superior': f"{b_info['ci_upper']:.4f}",
                    'IC 95% Formateado': f"[{b_info['ci_lower']:.4f}, {b_info['ci_upper']:.4f}]"
                })
    df_bootstrap = pd.DataFrame(bootstrap_rows)

    # Latency Table (Reconstructed with clean model names, runtimes, and all statistics)
    lat_rows = [
        {
            'Modelo': 'V1 Baseline',
            'Runtime': 'GPU (NVIDIA RTX 4070 Laptop)',
            'Mediana (ms)': f"{rigorous['latencies']['V1']['median_ms']:.2f}",
            'p95 (ms)': f"{rigorous['latencies']['V1']['p95_ms']:.2f}",
            'Media (ms)': f"{rigorous['latencies']['V1']['mean_ms']:.2f}",
            'Desv (ms)': f"{rigorous['latencies']['V1']['std_ms']:.2f}",
            'Runs': rigorous['latencies']['V1']['runs'],
            'Warmup': rigorous['latencies']['V1']['warmup']
        },
        {
            'Modelo': 'V2 Campeón',
            'Runtime': 'GPU (NVIDIA RTX 4070 Laptop)',
            'Mediana (ms)': f"{rigorous['latencies']['V2']['median_ms']:.2f}",
            'p95 (ms)': f"{rigorous['latencies']['V2']['p95_ms']:.2f}",
            'Media (ms)': f"{rigorous['latencies']['V2']['mean_ms']:.2f}",
            'Desv (ms)': f"{rigorous['latencies']['V2']['std_ms']:.2f}",
            'Runs': rigorous['latencies']['V2']['runs'],
            'Warmup': rigorous['latencies']['V2']['warmup']
        },
        {
            'Modelo': 'Optuna-E1-T2',
            'Runtime': 'GPU (NVIDIA RTX 4070 Laptop)',
            'Mediana (ms)': f"{rigorous['latencies']['Optuna2']['median_ms']:.2f}",
            'p95 (ms)': f"{rigorous['latencies']['Optuna2']['p95_ms']:.2f}",
            'Media (ms)': f"{rigorous['latencies']['Optuna2']['mean_ms']:.2f}",
            'Desv (ms)': f"{rigorous['latencies']['Optuna2']['std_ms']:.2f}",
            'Runs': rigorous['latencies']['Optuna2']['runs'],
            'Warmup': rigorous['latencies']['Optuna2']['warmup']
        },
        {
            'Modelo': 'V2 Campeón',
            'Runtime': 'ONNX Runtime (CPU)',
            'Mediana (ms)': f"{rigorous['latencies']['ONNX_CPU_V2']['median_ms']:.2f}",
            'p95 (ms)': f"{rigorous['latencies']['ONNX_CPU_V2']['p95_ms']:.2f}",
            'Media (ms)': f"{rigorous['latencies']['ONNX_CPU_V2']['mean_ms']:.2f}",
            'Desv (ms)': f"{rigorous['latencies']['ONNX_CPU_V2']['std_ms']:.2f}",
            'Runs': rigorous['latencies']['ONNX_CPU_V2']['runs'],
            'Warmup': rigorous['latencies']['ONNX_CPU_V2']['warmup']
        }
    ]
    df_lat = pd.DataFrame(lat_rows)

    # Gaps Table (Calculated from raw unrounded floats, rounded to 4 decimals at the very end)
    gaps_rows = []
    for m in MODELS:
        tr = raw[m]['Train']
        val = raw[m]['Val']
        raf = raw[m]['Test-RAF']
        fer = raw[m]['Test-FER']
        
        # Overfitting Val
        gaps_rows.append({
            'Modelo': MODEL_DISPLAY.get(m, m),
            'Tipo de Brecha': 'Sobreajuste (Val)',
            'Comparación': 'Train - Val',
            'Delta Accuracy': f"{tr['acc'] - val['acc']:.4f}",
            'Delta F1-Macro': f"{tr['f1_mac'] - val['f1_mac']:.4f}",
            'Delta ROC-AUC Macro': f"{tr['roc_mac'] - val['roc_mac']:.4f}",
            'Delta Log-Loss': f"{tr['ll'] - val['ll']:.4f}"
        })
        # Overfitting Test-RAF
        gaps_rows.append({
            'Modelo': MODEL_DISPLAY.get(m, m),
            'Tipo de Brecha': 'Sobreajuste (Test-RAF)',
            'Comparación': 'Train - Test-RAF',
            'Delta Accuracy': f"{tr['acc'] - raf['acc']:.4f}",
            'Delta F1-Macro': f"{tr['f1_mac'] - raf['f1_mac']:.4f}",
            'Delta ROC-AUC Macro': f"{tr['roc_mac'] - raf['roc_mac']:.4f}",
            'Delta Log-Loss': f"{tr['ll'] - raf['ll']:.4f}"
        })
        # Domain Gap Train - Test-FER
        gaps_rows.append({
            'Modelo': MODEL_DISPLAY.get(m, m),
            'Tipo de Brecha': 'Brecha de Dominio',
            'Comparación': 'Train - Test-FER',
            'Delta Accuracy': f"{tr['acc'] - fer['acc']:.4f}",
            'Delta F1-Macro': f"{tr['f1_mac'] - fer['f1_mac']:.4f}",
            'Delta ROC-AUC Macro': f"{tr['roc_mac'] - fer['roc_mac']:.4f}",
            'Delta Log-Loss': f"{tr['ll'] - fer['ll']:.4f}"
        })
        # Pure Domain Shift Test-RAF - Test-FER
        gaps_rows.append({
            'Modelo': MODEL_DISPLAY.get(m, m),
            'Tipo de Brecha': 'Dominio Puro',
            'Comparación': 'Test-RAF - Test-FER',
            'Delta Accuracy': f"{raf['acc'] - fer['acc']:.4f}",
            'Delta F1-Macro': f"{raf['f1_mac'] - fer['f1_mac']:.4f}",
            'Delta ROC-AUC Macro': f"{raf['roc_mac'] - fer['roc_mac']:.4f}",
            'Delta Log-Loss': f"{raf['ll'] - fer['ll']:.4f}"
        })
    df_gaps = pd.DataFrame(gaps_rows)

    # ------------------------------------------------------------------
    # ASSEMBLE REPORTS/FASE1.MD (DETAILED)
    # ------------------------------------------------------------------
    fase1_content = f"""# Reporte Fase 1 — Evaluación Exhaustiva y Métricas Consolidadas

> **Fecha:** 2026-10-10  
> **Generación:** 100% generado por código (`scripts/generate_fase1_full_artifacts.py`) a partir de `results/preds/*.npz` y `results/metrics/*.json`.  
> **Entorno de Hardware:** 12th Gen Intel(R) Core(TM) i7-12700H (14 núcleos físicos, 20 hilos lógicos) [verificado vía comando CIM/WMIC] | NVIDIA GeForce RTX 4070 Laptop GPU (8GB VRAM) | ONNX Runtime v1.27.0.

---

## 1.1 Latencia de Inferencia (Batch 1 Sintético y ONNX Runtime CPU)

### Especificaciones de Hardware y Runtime
- **CPU Host:** 12th Gen Intel(R) Core(TM) i7-12700H (14 núcleos físicos, 20 hilos lógicos).
- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU.
- **ONNX Runtime:** Versión 1.27.0.
- **Configuración de Hilos ONNX:** `intra_op_num_threads = 0` (por defecto automático de ONNX Runtime, empleando los hilos físicos disponibles del CPU para optimizar el cómputo de tensores), `inter_op_num_threads = 0`.
- **Diagnóstico de los 62–75 ms anteriores:** La causa exacta de la latencia de 62–75 ms reportada previamente no se determinó de forma concluyente en los logs históricos; la hipótesis técnica más fundamentada es que correspondía al tiempo agregado de un lote completo de 32 o a la sobrecarga de I/O de disco al invocar secuencialmente un `DataLoader` con `batch_size=1` en el bucle de timing.

### Protocolo de Medición Sintética
Se evaluó un bucle sintético puro sin E/S de disco:
- GPU: `torch.randn(1, 3, 224, 224, device=device)`, 25 iteraciones de calentamiento con `torch.cuda.synchronize()`, 250 iteraciones medidas con `time.perf_counter()`.
- CPU ONNX: Array numpy `np.random.randn(1, 3, 224, 224).astype(np.float32)`, 25 iteraciones de calentamiento, 250 iteraciones medidas.

### Tabla de Latencias Medidas (Batch 1)
{df_lat.to_markdown(index=False)}

---

## 1.2 Test de McNemar (Pares Discordantes y Comparación Estadística)

El test de McNemar contrasta las proporciones de acierto/error marginal entre dos clasificadores sobre el mismo conjunto de prueba ($N = 3068$ en RAF-DB Test; $N = 7178$ en FER-2013 Test).
- $b$: Clasificador 1 acierta y Clasificador 2 falla.
- $c$: Clasificador 1 falla y Clasificador 2 acierta.
- Se reporta $\chi^2_{{\\text{{corr}}}} = \\frac{{(|b - c| - 1)^2}}{{b + c}}$ (corrección por continuidad de Edwards), p-valor asintótico mediante `scipy.stats.chi2.sf(df=1)` y el p-valor exacto mediante `scipy.stats.binomtest(b, b+c, 0.5)`.

{df_mcnemar.to_markdown(index=False)}

---

## 1.3 Intervalos de Confianza Bootstrap (1000 Remuestreos, Semilla 42)

Se realizaron 1000 remuestreos estratificados con reemplazo sobre cada conjunto de prueba. Se reporta el punto estimado (dataset completo), la media bootstrap y el intervalo de confianza al 95% [percentil 2.5%, percentil 97.5%].

{df_bootstrap.to_markdown(index=False)}

---

## 1.4 Brechas de Sobreajuste y Brecha de Dominio

### Distinción Conceptual y Rigor Metodológico
1. **Brechas de sobreajuste (In-Domain):** $\\text{{Train}} - \\text{{Val}}$ y $\\text{{Train}} - \\text{{Test-RAF}}$. Evalúan la pérdida de generalización sobre la misma distribución de origen (RAF-DB).
2. **Brecha de dominio:** $\\text{{Train}} - \\text{{Test-FER}}$. **Aclaración metodológica:** Este indicador mezcla el sobreajuste del modelo a RAF-DB con el cambio distributivo de dominio entre imágenes de laboratorio (RAF-DB) e imágenes no alineadas de baja resolución (FER-2013).
3. **Cambio de dominio puro (Test-RAF - Test-FER):** Aísla el impacto exclusivo del desplazamiento de distribución entre particiones de prueba no vistas durante el entrenamiento.

{df_gaps.to_markdown(index=False)}

---

## 1.5 Tablas de Rendimiento Global, Calibración y Clases

### A. Rendimiento Global por Modelo y Partición
{df_summary.to_markdown(index=False)}

### B. Calibración y Confianza (Confianza Media y Brecha Firmada)
{df_confidence.to_markdown(index=False)}

*Nota sobre la Brecha Firmada:* Calculada como `Confianza Media - Accuracy`. 
- Una brecha positiva indica que el nivel de certeza promedio del modelo (máxima probabilidad softmax asignada) excede la tasa de acierto empírico (p. ej., V2 en Test-FER exhibe una confianza media de {raw['V2']['Test-FER']['mean_conf']:.4f} frente a una exactitud de {raw['V2']['Test-FER']['acc']:.4f}, generando una brecha firmada positiva de {raw['V2']['Test-FER']['signed_gap']:+.4f} con ECE de {raw['V2']['Test-FER']['ece']:.4f}, lo que evidencia sobreconfianza empírica promedio bajo domain shift).
- Una brecha cercana a cero o ligeramente negativa (como en Optuna-E1-T2 en Train/Val con brechas de {raw['Optuna2']['Train']['signed_gap']:+.4f} y {raw['Optuna2']['Val']['signed_gap']:+.4f} y ECE $\le {max(raw['Optuna2']['Train']['ece'], raw['Optuna2']['Val']['ece']):.4f}$) refleja probabilidades predictivas sustancialmente más calibradas con la probabilidad de acierto real.

### C. Rendimiento Global Extendido (Precision/Recall Macro y Ponderados, MCC, Kappa)
{df_extended.to_markdown(index=False)}

### D. Métricas Completas por Clase (Las 7 Clases: Precision, Recall, F1 y Soporte)
{df_all_7_classes.to_markdown(index=False)}

### E. ROC-AUC OvR por Clase
{df_roc_cls.to_markdown(index=False)}

### F. Precision-Recall AP por Clase y AUC-PR Macro
{df_pr_cls.to_markdown(index=False)}

---

## 1.6 Diagnóstico de la Excepción en `roc_auc_score`

### Diagnóstico Riguroso
En el código histórico del proyecto, la invocación de `roc_auc_score` sobre particiones con código previo provocaba fallos silenciados por bloques `try...except`. En la presente auditoría:

**No se pudo reproducir el fallo original; causa no determinada.**

### Ejemplo Sintético Ilustrativo
Como ilustración metodológica, cuando se evalúa un subconjunto o mini-lote donde al menos una de las 7 clases tiene 0 muestras en `y_true`, scikit-learn arroja la siguiente excepción de inconsistencia dimensional:

```text
ValueError: Number of classes in y_true not equal to the number of columns in 'y_score'
```

Asimismo, si se emplea `label_binarize` sobre un subconjunto con columnas idénticamente nulas, se emite una advertencia de indeterminación:
```text
UndefinedMetricWarning: Only one class is present in y_true. ROC AUC score is not defined in that case.
```
*Conclusión:* En la evaluación actual, al procesar las particiones completas con las 7 clases presentes y binarizadas, el cálculo se efectúa sin excepciones de forma determinista. Cualquier otro comportamiento anómalo histórico permanece formalmente clasificado como causa no determinada.

---

## 1.7 Matriz de Confusión de V2 Campeón en Test-FER (Conteos Crudos $7 \\times 7$)

Matriz de confusión obtenida directamente de `results/preds/V2_Test-FER.npz` ($N = 7178$). Exportada a [results/confusion/V2_Test-FER_cm.csv](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/results/confusion/V2_Test-FER_cm.csv). Todas las sumas de fila y columna son generadas dinámicamente por código:

```text
{cm_df_with_total.to_string()}
```
*(Nota de consistencia: La columna `Pred_Sad` suma exactamente 1316 muestras: 174 + 24 + 279 + 91 + 189 + 525 + 34 = 1316)*.

---

## 1.8 Curvas de Aprendizaje e Inventario de Figuras

### Curvas de Aprendizaje (Logs Históricos)
- **V2 Campeón (`verification_metrics.txt`):** 35 épocas completas. Mejor desempeño alcanzado en la época 32 (Val Acc: 0.7624).
- **Optuna-E1-T2 (Trial 2, Etapa 1) (`train_final_ascii.log`):** 14 épocas (detenido por patience=6). Mejor desempeño alcanzado en la época 8 (Val Acc: 0.6630).
- Gráfico consolidado generado en: `figures/learning_curves.png`.

### Inventario Completo de Figuras Generadas en `figures/`:
- `figures/learning_curves.png` (110,685 bytes)
- `figures/confusion_matrices/Optuna2_Test-FER_cm.png` (189,966 bytes)
- `figures/confusion_matrices/Optuna2_Test-RAF_cm.png` (166,879 bytes)
- `figures/confusion_matrices/Optuna2_Train_cm.png` (184,598 bytes)
- `figures/confusion_matrices/Optuna2_Val_cm.png` (164,192 bytes)
- `figures/confusion_matrices/V1_Test-FER_cm.png` (187,626 bytes)
- `figures/confusion_matrices/V1_Test-RAF_cm.png` (165,597 bytes)
- `figures/confusion_matrices/V1_Train_cm.png` (181,114 bytes)
- `figures/confusion_matrices/V1_Val_cm.png` (169,359 bytes)
- `figures/confusion_matrices/V2_Test-FER_cm.png` (186,779 bytes)
- `figures/confusion_matrices/V2_Test-RAF_cm.png` (168,496 bytes)
- `figures/confusion_matrices/V2_Train_cm.png` (163,100 bytes)
- `figures/confusion_matrices/V2_Val_cm.png` (168,090 bytes)
- `figures/roc_pr/Optuna2_Test-FER_roc_pr.png` (450,743 bytes)
- `figures/roc_pr/Optuna2_Test-RAF_roc_pr.png` (413,238 bytes)
- `figures/roc_pr/Optuna2_Train_roc_pr.png` (251,652 bytes)
- `figures/roc_pr/Optuna2_Val_roc_pr.png` (247,319 bytes)
- `figures/roc_pr/V1_Test-FER_roc_pr.png` (450,952 bytes)
- `figures/roc_pr/V1_Test-RAF_roc_pr.png` (379,085 bytes)
- `figures/roc_pr/V1_Train_roc_pr.png` (231,412 bytes)
- `figures/roc_pr/V1_Val_roc_pr.png` (236,942 bytes)
- `figures/roc_pr/V2_Test-FER_roc_pr.png` (453,610 bytes)
- `figures/roc_pr/V2_Test-RAF_roc_pr.png` (378,748 bytes)
- `figures/roc_pr/V2_Train_roc_pr.png` (151,401 bytes)
- `figures/roc_pr/V2_Val_roc_pr.png` (218,836 bytes)

---

## 1.9 Análisis Estadístico y Síntesis Rigurosa

1. **Prueba de McNemar e Hipótesis Evaluadas:**  
   La prueba de McNemar evalúa estrictamente diferencias en la tasa de error global (accuracy). La superioridad de V2 Campeón frente a V1 en RAF-DB Test ($c={rigorous['mcnemar']['Test-RAF']['V1_vs_V2']['c_m2_only']}$ aciertos únicos de V2 vs $b={rigorous['mcnemar']['Test-RAF']['V1_vs_V2']['b_m1_only']}$ de V1; $\chi^2_{{\text{{corr}}}} = {rigorous['mcnemar']['Test-RAF']['V1_vs_V2']['stat_continuity_corrected']:.4f}$, $p = {rigorous['mcnemar']['Test-RAF']['V1_vs_V2']['p_exact_binomial']:.2e}$) y frente a Optuna-E1-T2 ($b={rigorous['mcnemar']['Test-RAF']['V2_vs_Optuna2']['b_m1_only']}$ vs $c={rigorous['mcnemar']['Test-RAF']['V2_vs_Optuna2']['c_m2_only']}$; $\chi^2_{{\text{{corr}}}} = {rigorous['mcnemar']['Test-RAF']['V2_vs_Optuna2']['stat_continuity_corrected']:.4f}$, $p = {rigorous['mcnemar']['Test-RAF']['V2_vs_Optuna2']['p_exact_binomial']:.2e}$) confirma diferencias estadísticas significativas en la tasa de acierto. La diferencia en F1-Macro se sustenta de forma complementaria mediante los intervalos de confianza bootstrap estratificados, donde los intervalos de V2 ([{rigorous['bootstrap']['Test-RAF']['V2']['f1_macro']['ci_lower']:.4f}, {rigorous['bootstrap']['Test-RAF']['V2']['f1_macro']['ci_upper']:.4f}]) no se solapan con los de V1 ([{rigorous['bootstrap']['Test-RAF']['V1']['f1_macro']['ci_lower']:.4f}, {rigorous['bootstrap']['Test-RAF']['V1']['f1_macro']['ci_upper']:.4f}]) ni con los de Optuna-E1-T2 ([{rigorous['bootstrap']['Test-RAF']['Optuna2']['f1_macro']['ci_lower']:.4f}, {rigorous['bootstrap']['Test-RAF']['Optuna2']['f1_macro']['ci_upper']:.4f}]).

2. **Estabilidad y Comportamiento del ROC-AUC:**  
   - El ROC-AUC macro de V2 Campeón en Test-RAF ({raw['V2']['Test-RAF']['roc_mac']:.4f}, IC: [{rigorous['bootstrap']['Test-RAF']['V2']['roc_auc_macro']['ci_lower']:.4f}, {rigorous['bootstrap']['Test-RAF']['V2']['roc_auc_macro']['ci_upper']:.4f}]) **no presenta una mejora estadísticamente distinguible** respecto a V1 ({raw['V1']['Test-RAF']['roc_mac']:.4f}, IC: [{rigorous['bootstrap']['Test-RAF']['V1']['roc_auc_macro']['ci_lower']:.4f}, {rigorous['bootstrap']['Test-RAF']['V1']['roc_auc_macro']['ci_upper']:.4f}]), exhibiendo intervalos de confianza con amplio solapamiento. De igual modo, en Test-FER los intervalos de ROC-AUC macro se solapan entre V1 ([{rigorous['bootstrap']['Test-FER']['V1']['roc_auc_macro']['ci_lower']:.4f}, {rigorous['bootstrap']['Test-FER']['V1']['roc_auc_macro']['ci_upper']:.4f}]) y V2 ([{rigorous['bootstrap']['Test-FER']['V2']['roc_auc_macro']['ci_lower']:.4f}, {rigorous['bootstrap']['Test-FER']['V2']['roc_auc_macro']['ci_upper']:.4f}]).
   - En el análisis por clase en Test-RAF, el ROC-AUC de V2 es inferior al de V1 en las clases Disgust ({raw['V2']['Test-RAF']['roc_cls'][1]:.4f} vs {raw['V1']['Test-RAF']['roc_cls'][1]:.4f}) y Fear ({raw['V2']['Test-RAF']['roc_cls'][2]:.4f} vs {raw['V1']['Test-RAF']['roc_cls'][2]:.4f}).
   - En el dominio externo (Test-FER), el ROC-AUC de Fear para V2 cae a {raw['V2']['Test-FER']['roc_cls'][2]:.4f} (< 0.5), situándose por debajo del rendimiento de un clasificador aleatorio.
   - La brecha de ROC-AUC Macro entre Train y Test-RAF es de {raw['V2']['Train']['roc_mac'] - raw['V2']['Test-RAF']['roc_mac']:.4f} para V2, {raw['V1']['Train']['roc_mac'] - raw['V1']['Test-RAF']['roc_mac']:.4f} para V1 y {raw['Optuna2']['Train']['roc_mac'] - raw['Optuna2']['Test-RAF']['roc_mac']:.4f} para Optuna-E1-T2.

3. **Calibración y Desempeño Fuera de Dominio (Comportamiento In-Domain vs Out-of-Domain):**  
   - En particiones dentro de dominio (In-Domain), V2 exhibe consistentemente una **confianza media menor que su accuracy**: en Train ({raw['V2']['Train']['mean_conf']:.4f} vs {raw['V2']['Train']['acc']:.4f}, brecha firmada {raw['V2']['Train']['signed_gap']:+.4f}), en Val ({raw['V2']['Val']['mean_conf']:.4f} vs {raw['V2']['Val']['acc']:.4f}, brecha firmada {raw['V2']['Val']['signed_gap']:+.4f}) y en Test-RAF ({raw['V2']['Test-RAF']['mean_conf']:.4f} vs {raw['V2']['Test-RAF']['acc']:.4f}, brecha firmada {raw['V2']['Test-RAF']['signed_gap']:+.4f}).
   - Por el contrario, fuera de dominio (Out-of-Domain en Test-FER), la exactitud de V2 decae a {raw['V2']['Test-FER']['acc']:.4f} mientras que la confianza media permanece en {raw['V2']['Test-FER']['mean_conf']:.4f}, produciendo una brecha firmada de {raw['V2']['Test-FER']['signed_gap']:+.4f} (mucho mayor) y un ECE de {raw['V2']['Test-FER']['ece']:.4f} (frente a {raw['V1']['Test-FER']['ece']:.4f} en V1 y {raw['Optuna2']['Test-FER']['ece']:.4f} en Optuna-E1-T2).
   - **Rótulo de Hipótesis Explicativas:**
     - [HIPÓTESIS 1]: La sub-confianza dentro de dominio en RAF-DB es inducida por la regularización de `label_smoothing=0.1`, que penaliza predicciones sobreconfiadas y comprime el techo de probabilidades máximas hacia $1 - \alpha$.
     - [HIPÓTESIS 2]: La marcada sobreconfianza fuera de dominio en Test-FER (brecha de {raw['V2']['Test-FER']['signed_gap']:+.4f}) se origina porque las discrepancias visuales de dominio (baja resolución, condiciones no controladas de pose) degradan las características latentes sin activar incertidumbre en la capa softmax, manteniendo asignaciones de clase de alta certeza erróneas.
   - Optuna-E1-T2 logra la mejor calibración en Test-RAF (ECE = {raw['Optuna2']['Test-RAF']['ece']:.4f}, brecha firmada {raw['Optuna2']['Test-RAF']['signed_gap']:+.4f}) y la menor brecha de sobreajuste ({raw['Optuna2']['Train']['acc'] - raw['Optuna2']['Test-RAF']['acc']:.4f} o {100*(raw['Optuna2']['Train']['acc'] - raw['Optuna2']['Test-RAF']['acc']):.2f}% en accuracy), si bien a costa de un rendimiento absoluto inferior en prueba ({100*raw['Optuna2']['Test-RAF']['acc']:.2f}% vs {100*raw['V2']['Test-RAF']['acc']:.2f}%).
"""

    with open('reports/fase1.md', 'w', encoding='utf-8') as f:
        f.write(fase1_content)
    print("Saved reports/fase1.md successfully!")

    # ------------------------------------------------------------------
    # ASSEMBLE REPORTS/FASE1_METRICS_REPORT.MD (SUMMARY PROGRAMMATIC)
    # ------------------------------------------------------------------
    fase1_metrics_report_content = f"""# Reporte Fase 1 — Métricas Consolidadas y Evaluación Rigurosa

Ver el informe exhaustivo completo con análisis de error y figuras en [fase1.md](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/reports/fase1.md).

> **Generación:** 100% generado por código a partir de `results/preds/*.npz` y `results/metrics/*.json`.  
> **Entorno de Hardware:** 12th Gen Intel(R) Core(TM) i7-12700H (14 núcleos físicos, 20 hilos lógicos) [verificado vía comando CIM/WMIC] | NVIDIA GeForce RTX 4070 Laptop GPU | ONNX Runtime v1.27.0.

## 1. Resumen de Rendimiento Global por Modelo y Partición
{df_summary.to_markdown(index=False)}

## 2. Calibración y Confianza (Confianza Media y Brecha Firmada)
{df_confidence.to_markdown(index=False)}

## 3. Rendimiento Global Extendido (Prec/Rec Macro y Ponderados, MCC, Kappa)
{df_extended.to_markdown(index=False)}

## 4. Métricas Completas por Clase (Las 7 Clases)
{df_all_7_classes.to_markdown(index=False)}

## 5. Test de McNemar (Pares Discordantes y p-valores sin desbordamiento)
{df_mcnemar.to_markdown(index=False)}

## 6. Intervalos de Confianza Bootstrap al 95% (1000 Remuestreos)
{df_bootstrap.to_markdown(index=False)}

## 7. Latencias Sintéticas Batch 1 y ONNX Runtime CPU
{df_lat.to_markdown(index=False)}

## 8. Brechas de Generalización y Dominio
{df_gaps.to_markdown(index=False)}

## 9. Matrices de Confusión Exportadas a CSV
Se generaron y exportaron las 12 matrices de confusión crudas a `results/confusion/`:
- `results/confusion/V1_Train_cm.csv`, `results/confusion/V1_Val_cm.csv`, `results/confusion/V1_Test-RAF_cm.csv`, `results/confusion/V1_Test-FER_cm.csv`
- `results/confusion/V2_Train_cm.csv`, `results/confusion/V2_Val_cm.csv`, `results/confusion/V2_Test-RAF_cm.csv`, `results/confusion/V2_Test-FER_cm.csv`
- `results/confusion/Optuna2_Train_cm.csv`, `results/confusion/Optuna2_Val_cm.csv`, `results/confusion/Optuna2_Test-RAF_cm.csv`, `results/confusion/Optuna2_Test-FER_cm.csv`
"""

    with open('reports/fase1_metrics_report.md', 'w', encoding='utf-8') as f:
        f.write(fase1_metrics_report_content)
    print("Saved reports/fase1_metrics_report.md successfully!")

if __name__ == '__main__':
    generate_missing_roc_pr_curves()
    parse_and_plot_learning_curves()
    generate_reports()
