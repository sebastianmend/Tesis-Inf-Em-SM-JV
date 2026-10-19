import os
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, log_loss,
    confusion_matrix, precision_recall_fscore_support, roc_auc_score
)
from sklearn.preprocessing import label_binarize
from scipy import stats

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

class HybridFERModelV2(nn.Module):
    def __init__(self, num_classes=7, dropout_p=0.3):
        super().__init__()
        import torchvision
        self.features = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1).features
        for param in self.features.parameters():
            param.requires_grad = False
        self.pos_embedding = nn.Parameter(torch.zeros(1, 49, 1280))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=1280, nhead=8, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(1280, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        B, C, H, W = x.shape
        x = x.view(B, C, H*W).permute(0, 2, 1)
        x = x + self.pos_embedding
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)

def get_eval_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def compute_metrics(y_true, y_pred, probs):
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    f1_wei = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    ll = float(log_loss(y_true, probs))
    labels_bin = label_binarize(y_true, classes=range(7))
    try:
        roc_mac = float(roc_auc_score(labels_bin, probs, average='macro', multi_class='ovr'))
    except Exception:
        roc_mac = 0.0

    prec_cls, rec_cls, f1_cls, supp_cls = precision_recall_fscore_support(y_true, y_pred, labels=range(7), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(7))

    real_disgust = int(np.sum(y_true == 1))
    pred_disgust = int(np.sum(y_pred == 1))
    disgust_ratio = float(pred_disgust / real_disgust) if real_disgust > 0 else 0.0

    real_surprise = int(np.sum(y_true == 6))
    pred_surprise = int(np.sum(y_pred == 6))
    surprise_ratio = float(pred_surprise / real_surprise) if real_surprise > 0 else 0.0

    real_neutral = int(np.sum(y_true == 4))
    neutral_to_disgust = int(cm[4, 1])
    neutral_to_surprise = int(cm[4, 6])
    rate_neutral_to_disgust = float(neutral_to_disgust / real_neutral) if real_neutral > 0 else 0.0
    rate_neutral_to_surprise = float(neutral_to_surprise / real_neutral) if real_neutral > 0 else 0.0

    per_class = {}
    for i, cname in enumerate(CLASSES):
        per_class[cname] = {
            'precision': float(prec_cls[i]),
            'recall': float(rec_cls[i]),
            'f1': float(f1_cls[i]),
            'support': int(supp_cls[i])
        }

    return {
        'accuracy': acc,
        'balanced_accuracy': bal_acc,
        'f1_macro': f1_mac,
        'f1_weighted': f1_wei,
        'roc_auc_macro': roc_mac,
        'log_loss': ll,
        'disgust_ratio_pred_real': disgust_ratio,
        'surprise_ratio_pred_real': surprise_ratio,
        'rate_neutral_to_disgust': rate_neutral_to_disgust,
        'rate_neutral_to_surprise': rate_neutral_to_surprise,
        'per_class': per_class,
        'confusion_matrix': cm.tolist()
    }

def evaluate_model_on_loader(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            prob = torch.softmax(out, dim=1).cpu().numpy()
            pred = np.argmax(prob, axis=1)
            all_preds.extend(pred)
            all_labels.extend(y.numpy())
            all_probs.extend(prob)
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    probs = np.array(all_probs)
    return y_true, y_pred, probs

def compute_ci(data, confidence=0.95):
    n = len(data)
    m = float(np.mean(data))
    s = float(np.std(data, ddof=1))
    dof = n - 1
    t_crit = float(stats.t.ppf((1 + confidence) / 2, dof))
    margin = t_crit * (s / math.sqrt(n)) if n > 1 else 0.0
    return m, s, (m - margin, m + margin)

def main():
    import math
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo de evaluación: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    eval_trans = get_eval_transforms()
    raf_test_dir = Path('data/RAF-DB/DATASET/test')
    fer_test_dir = Path('data/FER-2013/test')

    raf_test_ds = ImageFolder(root=str(raf_test_dir), transform=eval_trans)
    fer_test_ds = ImageFolder(root=str(fer_test_dir), transform=eval_trans)

    raf_test_loader = DataLoader(raf_test_ds, batch_size=64, shuffle=False, num_workers=2)
    fer_test_loader = DataLoader(fer_test_ds, batch_size=64, shuffle=False, num_workers=2)

    print(f"RAF-DB Test: {len(raf_test_ds)} imágenes | Clases: {raf_test_ds.classes}")
    print(f"FER-2013 Test: {len(fer_test_ds)} imágenes | Clases: {fer_test_ds.classes}")

    out_metrics_dir = Path('results/cv/test_metrics')
    out_preds_dir = Path('results/cv/test_preds')
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    out_preds_dir.mkdir(parents=True, exist_ok=True)

    configs_to_evaluate = {
        'trial_21': {'name': 'Trial 21 (Optuna v2 Campeón)', 'dropout': 0.3606},
        'campeon': {'name': 'Campeón Manual V2 (CV)', 'dropout': 0.30}
    }

    full_results = {}

    for cfg_key, cfg_info in configs_to_evaluate.items():
        print(f"\n{'='*75}\nEVALUANDO CONFIGURACIÓN EN TEST: {cfg_info['name']} (5 FOLDS)\n{'='*75}")
        full_results[cfg_key] = {'raf_test': [], 'fer_test': []}

        for k in range(5):
            pth_path = Path(f'models/cv/{cfg_key}_fold{k}_best.pth')
            if not pth_path.exists():
                raise FileNotFoundError(f"Checkpoint no encontrado: {pth_path}")

            print(f" -> Cargando fold {k}: {pth_path}...")
            model = HybridFERModelV2(num_classes=7, dropout_p=cfg_info['dropout']).to(device)
            state = torch.load(pth_path, weights_only=True, map_location=device)
            model.load_state_dict(state)

            # 1. Eval RAF-DB Test
            t0 = time.time()
            y_true_raf, y_pred_raf, probs_raf = evaluate_model_on_loader(model, raf_test_loader, device)
            m_raf = compute_metrics(y_true_raf, y_pred_raf, probs_raf)
            m_raf['fold'] = k
            m_raf['time_sec'] = time.time() - t0
            full_results[cfg_key]['raf_test'].append(m_raf)
            np.savez_compressed(out_preds_dir / f"{cfg_key}_fold{k}_test_raf.npz", y_true=y_true_raf, y_pred=y_pred_raf, probs=probs_raf)
            print(f"    [Fold {k} RAF-Test] Acc: {m_raf['accuracy']:.4f} | F1-Mac: {m_raf['f1_macro']:.4f} | Tiempo: {m_raf['time_sec']:.1f}s")

            # 2. Eval FER-2013 Test
            t0 = time.time()
            y_true_fer, y_pred_fer, probs_fer = evaluate_model_on_loader(model, fer_test_loader, device)
            m_fer = compute_metrics(y_true_fer, y_pred_fer, probs_fer)
            m_fer['fold'] = k
            m_fer['time_sec'] = time.time() - t0
            full_results[cfg_key]['fer_test'].append(m_fer)
            np.savez_compressed(out_preds_dir / f"{cfg_key}_fold{k}_test_fer.npz", y_true=y_true_fer, y_pred=y_pred_fer, probs=probs_fer)
            print(f"    [Fold {k} FER-Test] Acc: {m_fer['accuracy']:.4f} | F1-Mac: {m_fer['f1_macro']:.4f} | Tiempo: {m_fer['time_sec']:.1f}s")

    # Also evaluate original champion model best_ft_hibrido_v2.pth for direct baseline comparison
    orig_champ_path = Path('models/best_ft_hibrido_v2.pth')
    if orig_champ_path.exists():
        print(f"\n{'='*75}\nEVALUANDO MODELO CAMPEÓN HISTÓRICO ORIGINAL ({orig_champ_path})\n{'='*75}")
        model_orig = HybridFERModelV2(num_classes=7, dropout_p=0.3).to(device)
        model_orig.load_state_dict(torch.load(orig_champ_path, weights_only=True, map_location=device))

        y_true_raf_orig, y_pred_raf_orig, probs_raf_orig = evaluate_model_on_loader(model_orig, raf_test_loader, device)
        m_raf_orig = compute_metrics(y_true_raf_orig, y_pred_raf_orig, probs_raf_orig)

        y_true_fer_orig, y_pred_fer_orig, probs_fer_orig = evaluate_model_on_loader(model_orig, fer_test_loader, device)
        m_fer_orig = compute_metrics(y_true_fer_orig, y_pred_fer_orig, probs_fer_orig)

        full_results['campeon_original_historico'] = {
            'raf_test': m_raf_orig,
            'fer_test': m_fer_orig
        }
        print(f"    [Original RAF-Test] Acc: {m_raf_orig['accuracy']:.4f} | F1-Mac: {m_raf_orig['f1_macro']:.4f}")
        print(f"    [Original FER-Test] Acc: {m_fer_orig['accuracy']:.4f} | F1-Mac: {m_fer_orig['f1_macro']:.4f}")

    # Save detailed JSON summary
    summary_path = out_metrics_dir / 'cv_test_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(full_results, f, indent=2)
    print(f"\nResultados guardados exitosamente en: {summary_path}")

    # Generate printout of consolidated statistics
    print("\n" + "="*80)
    print("RESUMEN ESTADÍSTICO DE EVALUACIÓN EN TEST NO SESGADO (FASE 4.7)")
    print("="*80)

    for ds_name in ['raf_test', 'fer_test']:
        d_label = "RAF-DB Test (In-Domain, N=3068)" if ds_name == 'raf_test' else "FER-2013 Test (Cross-Domain, N=7178)"
        print(f"\n>>> CONJUNTO DE PRUEBA: {d_label}")
        print("-" * 80)
        for cfg_key in ['campeon', 'trial_21']:
            folds = full_results[cfg_key][ds_name]
            accs = [f['accuracy'] for f in folds]
            f1s = [f['f1_macro'] for f in folds]
            bal_accs = [f['balanced_accuracy'] for f in folds]
            rocs = [f['roc_auc_macro'] for f in folds]
            losses = [f['log_loss'] for f in folds]
            disgust_f1 = [f['per_class']['Disgust']['f1'] for f in folds]
            surprise_f1 = [f['per_class']['Surprise']['f1'] for f in folds]
            disgust_p = [f['per_class']['Disgust']['precision'] for f in folds]
            surprise_p = [f['per_class']['Surprise']['precision'] for f in folds]
            disgust_r = [f['per_class']['Disgust']['recall'] for f in folds]
            surprise_r = [f['per_class']['Surprise']['recall'] for f in folds]
            disgust_ratio = [f['disgust_ratio_pred_real'] for f in folds]
            surprise_ratio = [f['surprise_ratio_pred_real'] for f in folds]
            n_to_d = [f['rate_neutral_to_disgust'] for f in folds]
            n_to_s = [f['rate_neutral_to_surprise'] for f in folds]

            acc_m, acc_s, _ = compute_ci(accs)
            f1_m, f1_s, _ = compute_ci(f1s)
            bal_m, bal_s, _ = compute_ci(bal_accs)
            roc_m, roc_s, _ = compute_ci(rocs)
            ll_m, ll_s, _ = compute_ci(losses)
            df1_m, df1_s, _ = compute_ci(disgust_f1)
            sf1_m, sf1_s, _ = compute_ci(surprise_f1)
            dp_m, dp_s, _ = compute_ci(disgust_p)
            sp_m, sp_s, _ = compute_ci(surprise_p)
            dr_m, dr_s, _ = compute_ci(disgust_r)
            sr_m, sr_s, _ = compute_ci(surprise_r)
            drat_m, drat_s, _ = compute_ci(disgust_ratio)
            srat_m, srat_s, _ = compute_ci(surprise_ratio)
            nd_m, nd_s, _ = compute_ci(n_to_d)
            ns_m, ns_s, _ = compute_ci(n_to_s)

            lbl = configs_to_evaluate[cfg_key]['name']
            print(f"\n  [{lbl}]")
            print(f"    Accuracy       : {acc_m*100:.2f}% +/- {acc_s*100:.2f}%")
            print(f"    Balanced Acc   : {bal_m*100:.2f}% +/- {bal_s*100:.2f}%")
            print(f"    F1-Macro       : {f1_m:.4f} +/- {f1_s:.4f}")
            print(f"    ROC-AUC Macro  : {roc_m:.4f} +/- {roc_s:.4f}")
            print(f"    Log-Loss       : {ll_m:.4f} +/- {ll_s:.4f}")
            print(f"    Disgust F1     : {df1_m:.4f} +/- {df1_s:.4f} | Prec: {dp_m:.4f} | Rec: {dr_m:.4f} | Pred/Real: {drat_m:.4f}")
            print(f"    Surprise F1    : {sf1_m:.4f} +/- {sf1_s:.4f} | Prec: {sp_m:.4f} | Rec: {sr_m:.4f} | Pred/Real: {srat_m:.4f}")
            print(f"    Neutral->Asco  : {nd_m*100:.2f}% +/- {nd_s*100:.2f}%")
            print(f"    Neutral->Sorpr : {ns_m*100:.2f}% +/- {ns_s*100:.2f}%")

if __name__ == '__main__':
    main()
