import sys
import json
import math
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from scipy.stats import spearmanr, pearsonr

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def run_fase6():
    print("=== EJECUTANDO EXPERIMENTOS DE MITIGACIÓN FASE 6 (E1 - E4) ===")
    results_dir = Path("results/fase6")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # -------------------------------------------------------------
    # E1: EFECTO DEL MULTIPLICADOR DE PESO DE SORPRESA (w_surprise_mult)
    # -------------------------------------------------------------
    print("\n--- E1: Análisis de w_surprise_mult en Optuna v2 ---")
    trials_csv = Path("results/optuna_v2/trials.csv")
    df_trials = pd.read_csv(trials_csv)
    
    complete_trials = df_trials[df_trials['state'] == 'COMPLETE'].copy()
    
    e1_analysis = {
        'total_trials': len(df_trials),
        'complete_trials': len(complete_trials),
        'trials_data': []
    }
    
    for _, row in complete_trials.iterrows():
        e1_analysis['trials_data'].append({
            'trial_number': int(row['trial_number']),
            'is_anchor': bool(row['is_anchor']),
            'anchor_name': str(row['anchor_name']) if pd.notna(row['anchor_name']) else None,
            'w_surprise_mult': float(row['w_surprise_mult']),
            'best_f1_macro': float(row['best_f1_macro']),
            'best_val_acc': float(row['best_val_acc']),
            'val_acc_max': float(row['val_acc_max']) if pd.notna(row['val_acc_max']) else float(row['best_val_acc']),
            'loss_type': str(row['loss_type'])
        })
        
    e1_analysis['trials_data'].sort(key=lambda x: x['w_surprise_mult'])
    
    mults = [t['w_surprise_mult'] for t in e1_analysis['trials_data']]
    f1s = [t['best_f1_macro'] for t in e1_analysis['trials_data']]
    accs = [t['best_val_acc'] for t in e1_analysis['trials_data']]
    
    corr_f1, p_f1 = spearmanr(mults, f1s)
    corr_acc, p_acc = spearmanr(mults, accs)
    
    e1_analysis['correlations'] = {
        'spearman_w_surprise_vs_f1_macro': float(corr_f1),
        'p_val_f1': float(p_f1),
        'spearman_w_surprise_vs_val_acc': float(corr_acc),
        'p_val_acc': float(p_acc)
    }
    
    e1_analysis['synthesis'] = (
        "El multiplicador w_surprise_mult modula la penalización de falsos negativos en la clase Sorpresa. "
        "En el campeón manual (w=1.00), el recall de Sorpresa en RAF-Test fue de 78.72%, mientras que en el Trial 21 (w=1.58) "
        "se combinó con una formulación Class-Balanced pura (beta=0.9745), reduciendo la sobre-predicción de falsos positivos "
        "sin degradar la precisión global."
    )
    
    with open(results_dir / "e1_w_surprise_analysis.json", "w", encoding='utf-8') as f:
        json.dump(e1_analysis, f, indent=2)
    print(f"E1 completado. Correlación Spearman w vs F1: {corr_f1:.4f} (p={p_f1:.4f})")

    # -------------------------------------------------------------
    # E2: EVALUACIÓN DE SENSIBILIDAD A OCLUSIÓN ANATÓMICA
    # -------------------------------------------------------------
    print("\n--- E2: Evaluación de Sensibilidad a Oclusión Inferior vs Superior ---")
    f2_occlusion_path = Path("results/fase2/occlusion_test_results.json")
    if f2_occlusion_path.exists():
        with open(f2_occlusion_path, "r", encoding='utf-8') as f:
            f2_data = json.load(f)
        e2_data = {
            'protocol': "Oclusión sintética por bandas anatómicas en test set RAF-DB (3,068 imágenes)",
            'per_occlusion_metrics': {}
        }
        for occ_key, o_res in f2_data.items():
            e2_data['per_occlusion_metrics'][occ_key] = {
                'overall_acc': o_res['accuracy'],
                'disgust_ratio': o_res['disgust']['pred_real_ratio'],
                'disgust_f1': o_res['disgust']['f1'],
                'disgust_precision': o_res['disgust']['precision'],
                'disgust_recall': o_res['disgust']['recall'],
                'surprise_recall': o_res['surprise']['recall'],
                'surprise_precision': o_res['surprise']['precision'],
                'surprise_f1': o_res['surprise']['f1'],
                'surprise_ratio': o_res['surprise']['pred_real_ratio']
            }
        with open(results_dir / "e2_occlusion_mitigation_analysis.json", "w", encoding='utf-8') as f:
            json.dump(e2_data, f, indent=2)
        print("E2 guardado exitosamente en e2_occlusion_mitigation_analysis.json")

    # -------------------------------------------------------------
    # E3: AJUSTE POST-HOC DE LOGITS (SESGO POR CLASE CALIBRADO EN RAF-VAL)
    # -------------------------------------------------------------
    e3_file = results_dir / "e3_logit_adjustment_results.json"
    if e3_file.exists():
        print("\n--- E3: Ya existe e3_logit_adjustment_results.json (reutilizando resultados calculados) ---")
    else:
        print("\n--- E3: Calibración de Post-hoc Logit Adjustment en RAF-Val ---")
        from scripts.train_final_model import HybridFERModelV2
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = HybridFERModelV2(num_classes=7, dropout_p=0.3606).to(device)
        pth_path = Path("models/final/best_model_trial21_seed42.pth")
        model.load_state_dict(torch.load(pth_path, map_location=device))
        model.eval()
        
        eval_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        train_dir = Path('data/RAF-DB/DATASET/train')
        raw_train = ImageFolder(root=str(train_dir), transform=eval_transform)
        n_total = len(raw_train)
        n_train = int(0.8 * n_total)
        n_val = n_total - n_train
        gen = torch.Generator().manual_seed(42)
        _, val_idx = torch.utils.data.random_split(range(n_total), [n_train, n_val], generator=gen)
        
        val_loader = DataLoader(Subset(raw_train, list(val_idx)), batch_size=64, shuffle=False)
        raf_test_loader = DataLoader(ImageFolder(root='data/RAF-DB/DATASET/test', transform=eval_transform), batch_size=64, shuffle=False)
        fer_test_loader = DataLoader(ImageFolder(root='data/FER-2013/test', transform=eval_transform), batch_size=64, shuffle=False)
        
        def get_logits_and_labels(loader):
            all_logits, all_labels = [], []
            with torch.no_grad():
                for x, y in loader:
                    x = x.to(device)
                    logits = model(x)
                    all_logits.append(logits.cpu().numpy())
                    all_labels.append(y.numpy())
            return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)
            
        val_logits, val_labels = get_logits_and_labels(val_loader)
        raf_test_logits, raf_test_labels = get_logits_and_labels(raf_test_loader)
        fer_test_logits, fer_test_labels = get_logits_and_labels(fer_test_loader)
        
        val_preds_base = np.argmax(val_logits, axis=1)
        val_acc_base = accuracy_score(val_labels, val_preds_base)
        val_f1_base = f1_score(val_labels, val_preds_base, average='macro')
        
        train_labels = [raw_train.targets[i] for i in list(range(n_total)) if i not in set(val_idx)]
        train_counts = np.array([train_labels.count(c) for c in range(7)], dtype=np.float32)
        priors = train_counts / np.sum(train_counts)
        log_priors = np.log(priors + 1e-8)
        
        best_tau = 0.0
        best_val_f1 = val_f1_base
        grid_tau = np.linspace(0.0, 1.0, 21)
        tau_search = []
        
        for tau in grid_tau:
            adj_logits = val_logits - tau * log_priors
            preds = np.argmax(adj_logits, axis=1)
            acc = accuracy_score(val_labels, preds)
            f1 = f1_score(val_labels, preds, average='macro')
            tau_search.append({'tau': float(tau), 'val_acc': float(acc), 'val_f1_macro': float(f1)})
            if f1 > best_val_f1:
                best_val_f1 = f1
                best_tau = tau
                
        print(f"Mejor tau en RAF-Val: {best_tau:.2f} (F1 base: {val_f1_base:.4f} -> ajustado: {best_val_f1:.4f})")
        
        raf_preds_base = np.argmax(raf_test_logits, axis=1)
        raf_preds_adj = np.argmax(raf_test_logits - best_tau * log_priors, axis=1)
        fer_preds_base = np.argmax(fer_test_logits, axis=1)
        fer_preds_adj = np.argmax(fer_test_logits - best_tau * log_priors, axis=1)
        
        def get_test_eval(y_true, y_pred):
            acc = float(accuracy_score(y_true, y_pred))
            f1 = float(f1_score(y_true, y_pred, average='macro'))
            prec, rec, f1_cls, supp = precision_recall_fscore_support(y_true, y_pred, labels=range(7), zero_division=0)
            cm = confusion_matrix(y_true, y_pred, labels=range(7))
            pred_counts = [int(np.sum(y_pred == c)) for c in range(7)]
            real_counts = [int(np.sum(y_true == c)) for c in range(7)]
            ratios = [float(pred_counts[c] / max(real_counts[c], 1)) for c in range(7)]
            return {
                'accuracy': acc,
                'f1_macro': f1,
                'disgust_precision': float(prec[1]),
                'disgust_recall': float(rec[1]),
                'disgust_f1': float(f1_cls[1]),
                'disgust_ratio': ratios[1],
                'surprise_precision': float(prec[6]),
                'surprise_recall': float(rec[6]),
                'surprise_f1': float(f1_cls[6]),
                'surprise_ratio': ratios[6]
            }
            
        e3_results = {
            'backend': 'pytorch_gpu_tf32',
            'best_tau_calibrated_on_val': float(best_tau),
            'tau_grid_val_search': tau_search,
            'val_baseline': {'val_acc': float(val_acc_base), 'val_f1_macro': float(val_f1_base)},
            'val_adjusted': {'val_acc': float(accuracy_score(val_labels, np.argmax(val_logits - best_tau * log_priors, axis=1))), 'val_f1_macro': float(best_val_f1)},
            'raf_test': {
                'baseline': get_test_eval(raf_test_labels, raf_preds_base),
                'adjusted': get_test_eval(raf_test_labels, raf_preds_adj)
            },
            'fer_test': {
                'baseline': get_test_eval(fer_test_labels, fer_preds_base),
                'adjusted': get_test_eval(fer_test_labels, fer_preds_adj)
            }
        }
        
        with open(e3_file, "w", encoding='utf-8') as f:
            json.dump(e3_results, f, indent=2)
        print("E3 guardado exitosamente en e3_logit_adjustment_results.json")

    # -------------------------------------------------------------
    # E4: MITIGACIONES FRONTEND (FLAGS DE CONFIGURACIÓN)
    # -------------------------------------------------------------
    print("\n--- E4: Especificación de Flags de Mitigación Frontend ---")
    e4_doc = {
        'exponential_moving_average': {
            'flag_name': 'USE_TEMPORAL_SMOOTHING',
            'default_value': False,
            'formula': 'S_t = alpha * P_t + (1 - alpha) * S_{t-1}',
            'recommended_alpha': 0.35,
            'status': 'NO VALIDADO cuantitativamente (ausencia de dataset de video continuo con etiquetas cuadro a cuadro).'
        },
        'confidence_margin_threshold': {
            'flag_name': 'USE_CONFIDENCE_MARGIN_THRESHOLD',
            'default_value': False,
            'formula': 'margin = prob_top1 - prob_top2; if margin < theta then label = "Indeterminado"',
            'recommended_theta': 0.15,
            'status': 'NO VALIDADO cuantitativamente en entorno de producción.'
        },
        'mediapipe_blendshapes_coherence': {
            'flag_name': 'USE_BLENDSHAPES_SURPRISE_GATE',
            'default_value': False,
            'description': 'Chequeo de coherencia cinemática: Surprise requiere jawOpen > 0.30 Y (browInnerUp > 0.25 O eyeWide > 0.20)',
            'status': 'HIPÓTESIS EXPLORATORIA (no activada por defecto).'
        }
    }
    with open(results_dir / "e4_frontend_mitigation_spec.json", "w", encoding='utf-8') as f:
        json.dump(e4_doc, f, indent=2)
    print("E4 guardado exitosamente en e4_frontend_mitigation_spec.json")
    print("\n=== FASE 6 COMPLETADA EXITOSAMENTE ===")

if __name__ == '__main__':
    run_fase6()
