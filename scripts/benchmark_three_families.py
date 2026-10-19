import os
import sys
import json
import time
import math
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, log_loss,
    confusion_matrix, precision_recall_fscore_support, roc_auc_score,
    matthews_corrcoef, cohen_kappa_score
)
from sklearn.preprocessing import label_binarize
from scipy import stats

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts.train_final_model import HybridFERModelV2

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# 1. ARQUITECTURAS
class PureCNNModel(nn.Module):
    def __init__(self, num_classes=7, dropout_p=0.3606):
        super().__init__()
        import torchvision
        backbone = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(1280, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

def build_mobilevit(num_classes=7):
    import transformers
    transformers.modeling_utils.check_torch_load_is_safe = lambda: None
    from transformers import MobileViTForImageClassification
    model = MobileViTForImageClassification.from_pretrained('apple/mobilevit-small', num_labels=num_classes, ignore_mismatched_sizes=True)
    return model

# 2. TRANSFORMS
def get_train_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_eval_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# 3. METRICAS
def compute_all_metrics(y_true, y_pred, probs):
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec_mac, rec_mac, f1_mac, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    prec_wei, rec_wei, f1_wei, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    mcc = float(matthews_corrcoef(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    ll = float(log_loss(y_true, probs))

    labels_bin = label_binarize(y_true, classes=range(7))
    try:
        roc_mac = float(roc_auc_score(labels_bin, probs, average='macro', multi_class='ovr'))
        roc_wei = float(roc_auc_score(labels_bin, probs, average='weighted', multi_class='ovr'))
    except Exception:
        roc_mac, roc_wei = 0.0, 0.0

    cm = confusion_matrix(y_true, y_pred, labels=range(7))

    # ECE (15 bins)
    confidences = np.max(probs, axis=1)
    predictions = y_pred
    bin_boundaries = np.linspace(0, 1, 16)
    ece = 0.0
    for i in range(15):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i+1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(predictions[in_bin] == y_true[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return {
        'accuracy': acc,
        'balanced_accuracy': bal_acc,
        'precision_macro': float(prec_mac),
        'recall_macro': float(rec_mac),
        'f1_macro': float(f1_mac),
        'precision_weighted': float(prec_wei),
        'recall_weighted': float(rec_wei),
        'f1_weighted': float(f1_wei),
        'mcc': mcc,
        'cohen_kappa': kappa,
        'log_loss': ll,
        'roc_auc_macro': roc_mac,
        'roc_auc_weighted': roc_wei,
        'ece_15_bins': float(ece),
        'confusion_matrix': cm.tolist()
    }

def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            if hasattr(out, 'logits'):
                out = out.logits
            prob = torch.softmax(out, dim=1).cpu().numpy()
            pred = np.argmax(prob, axis=1)
            all_preds.extend(pred)
            all_labels.extend(y.numpy())
            all_probs.extend(prob)
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

def mc_nemar_test(y_true, y_pred1, y_pred2):
    correct1 = (y_pred1 == y_true)
    correct2 = (y_pred2 == y_true)
    b = int(np.sum(correct1 & ~correct2)) # Model 1 correct, Model 2 wrong
    c = int(np.sum(~correct1 & correct2)) # Model 1 wrong, Model 2 correct
    if b + c == 0:
        return 0.0, 1.0
    # McNemar with Edwards continuity correction
    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    p_val = float(1.0 - stats.chi2.cdf(chi2, df=1))
    return float(chi2), p_val

def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        accs.append(accuracy_score(y_true[idx], y_pred[idx]))
        f1s.append(f1_score(y_true[idx], y_pred[idx], average='macro', zero_division=0))
    acc_ci = (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5)))
    f1_ci = (float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5)))
    return acc_ci, f1_ci

def train_baseline_model(model, train_loader, val_loader, criterion, epochs=12, lr=3.5e-4, wd=0.0229, device='cuda'):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    best_f1 = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            if hasattr(out, 'logits'): out = out.logits
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
        y_val_true, y_val_pred, probs_val = evaluate_model(model, val_loader, device)
        val_acc = accuracy_score(y_val_true, y_val_pred)
        val_f1 = f1_score(y_val_true, y_val_pred, average='macro', zero_division=0)
        scheduler.step(val_acc)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== BENCHMARK DE LAS TRES FAMILIAS: CNN vs ViT vs HÍBRIDO (FASE 5.2) ===")
    print(f"Dispositivo: {device}")

    # Splits estándar
    train_dir = Path('data/RAF-DB/DATASET/train')
    raw_train = ImageFolder(root=str(train_dir))
    n_total = len(raw_train)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train
    gen = torch.Generator().manual_seed(42)
    train_idx, val_idx = torch.utils.data.random_split(range(n_total), [n_train, n_val], generator=gen)
    train_indices = list(train_idx)
    val_indices = list(val_idx)

    train_ds_aug = Subset(ImageFolder(root=str(train_dir), transform=get_train_transforms()), train_indices)
    train_ds_clean = Subset(ImageFolder(root=str(train_dir), transform=get_eval_transforms()), train_indices)
    val_ds = Subset(ImageFolder(root=str(train_dir), transform=get_eval_transforms()), val_indices)
    raf_test_ds = ImageFolder(root='data/RAF-DB/DATASET/test', transform=get_eval_transforms())
    fer_test_ds = ImageFolder(root='data/FER-2013/test', transform=get_eval_transforms())

    train_loader_aug = DataLoader(train_ds_aug, batch_size=32, shuffle=True, num_workers=2)
    train_loader_clean = DataLoader(train_ds_clean, batch_size=64, shuffle=False, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)
    raf_test_loader = DataLoader(raf_test_ds, batch_size=64, shuffle=False, num_workers=2)
    fer_test_loader = DataLoader(fer_test_ds, batch_size=64, shuffle=False, num_workers=2)

    # Loss weights (CB Loss de Trial 21)
    train_labels = [raw_train.targets[i] for i in train_indices]
    counts = [train_labels.count(c) for c in range(7)]
    beta = 0.974525
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / np.array(effective_num)
    weights = weights / np.sum(weights) * 7.0
    weights[6] = weights[6] * 1.57997
    cb_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=cb_weights, label_smoothing=0.1)

    loaders = {
        'Train': train_loader_clean,
        'Val': val_loader,
        'Test-RAF': raf_test_loader,
        'Test-FER': fer_test_loader
    }

    models_dict = {}

    # 1. Híbrido Final (Ya entrenado y verificado en 5.1)
    print("\n--- Cargando Modelo Híbrido Final (Trial 21) ---")
    hyb_model = HybridFERModelV2(num_classes=7, dropout_p=0.3606).to(device)
    hyb_path = Path('models/final/best_model_trial21_seed42.pth')
    hyb_model.load_state_dict(torch.load(hyb_path, map_location=device))
    models_dict['Hibrido'] = {
        'model': hyb_model,
        'name': 'Híbrido (EfficientNet-B0 + Transformer)',
        'params': sum(p.numel() for p in hyb_model.parameters())
    }

    # 2. CNN Pura (EfficientNet-B0)
    print("\n--- Entrenando CNN Pura (EfficientNet-B0) con el mismo protocolo ---")
    cnn_model = PureCNNModel(num_classes=7, dropout_p=0.3606).to(device)
    cnn_model = train_baseline_model(cnn_model, train_loader_aug, val_loader, criterion, epochs=12, lr=3.5e-4, wd=0.0229, device=device)
    models_dict['CNN'] = {
        'model': cnn_model,
        'name': 'CNN Pura (EfficientNet-B0)',
        'params': sum(p.numel() for p in cnn_model.parameters())
    }

    # 3. ViT Ligero (MobileViT-small)
    print("\n--- Entrenando ViT Ligero (Apple MobileViT-small) con el mismo protocolo ---")
    mvit_model = build_mobilevit(num_classes=7).to(device)
    mvit_model = train_baseline_model(mvit_model, train_loader_aug, val_loader, criterion, epochs=12, lr=3.5e-4, wd=0.0229, device=device)
    models_dict['ViT'] = {
        'model': mvit_model,
        'name': 'ViT Ligero (Apple MobileViT-small)',
        'params': sum(p.numel() for p in mvit_model.parameters())
    }

    # EVALUACIÓN DE LAS 3 FAMILIAS EN LAS 4 PARTICIONES
    full_eval = {}
    preds_cache = {}

    for m_key, m_info in models_dict.items():
        print(f"\nEvaluando {m_info['name']} en todas las particiones...")
        full_eval[m_key] = {
            'name': m_info['name'],
            'params': m_info['params'],
            'partitions': {}
        }
        preds_cache[m_key] = {}
        for p_name, p_loader in loaders.items():
            t0 = time.time()
            y_true, y_pred, probs = evaluate_model(m_info['model'], p_loader, device)
            eval_time = time.time() - t0
            metrics = compute_all_metrics(y_true, y_pred, probs)
            metrics['eval_time_sec'] = eval_time

            # Bootstrap CI on test sets
            if p_name in ['Test-RAF', 'Test-FER']:
                acc_ci, f1_ci = bootstrap_ci(y_true, y_pred, n_boot=1000)
                metrics['bootstrap_ci_95'] = {
                    'accuracy': acc_ci,
                    'f1_macro': f1_ci
                }

            full_eval[m_key]['partitions'][p_name] = metrics
            preds_cache[m_key][p_name] = {'y_true': y_true, 'y_pred': y_pred}
            print(f"  [{p_name:<8}] Acc: {metrics['accuracy']*100:.2f}% | F1-Mac: {metrics['f1_macro']:.4f} | Log-Loss: {metrics['log_loss']:.4f}")

    # Brechas de sobreajuste (Train - Val, Train - Test)
    for m_key in models_dict.keys():
        p_data = full_eval[m_key]['partitions']
        full_eval[m_key]['gaps'] = {
            'train_val_acc': float(p_data['Train']['accuracy'] - p_data['Val']['accuracy']),
            'train_val_f1': float(p_data['Train']['f1_macro'] - p_data['Val']['f1_macro']),
            'train_raf_acc': float(p_data['Train']['accuracy'] - p_data['Test-RAF']['accuracy']),
            'train_raf_f1': float(p_data['Train']['f1_macro'] - p_data['Test-RAF']['f1_macro']),
            'train_fer_acc': float(p_data['Train']['accuracy'] - p_data['Test-FER']['accuracy']),
            'train_fer_f1': float(p_data['Train']['f1_macro'] - p_data['Test-FER']['f1_macro'])
        }

    # Comparación pareada (McNemar en Test-RAF y Test-FER)
    mcnemar_results = {}
    pairs = [('Hibrido', 'CNN'), ('Hibrido', 'ViT'), ('CNN', 'ViT')]
    for test_p in ['Test-RAF', 'Test-FER']:
        mcnemar_results[test_p] = {}
        y_ref = preds_cache['Hibrido'][test_p]['y_true']
        for m1, m2 in pairs:
            pred1 = preds_cache[m1][test_p]['y_pred']
            pred2 = preds_cache[m2][test_p]['y_pred']
            chi2, p_val = mc_nemar_test(y_ref, pred1, pred2)
            mcnemar_results[test_p][f"{m1}_vs_{m2}"] = {
                'chi2': chi2,
                'p_value': p_val,
                'significant_05': bool(p_val < 0.05)
            }

    full_eval['mcnemar_tests'] = mcnemar_results

    out_file = Path('results/final/three_families_comparison.json')
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(full_eval, f, indent=2)
    print(f"\nResultados guardados exitosamente en: {out_file}")

if __name__ == '__main__':
    main()
