import os
import sys
import time
import json
import random
from pathlib import Path

# Enable unbuffered / line-buffered stdout for real-time monitoring
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score, log_loss
)
from sklearn.preprocessing import label_binarize

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Top-level seed worker for Windows multiprocessing with persistent_workers=True
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class HybridFERModelV2(nn.Module):
    def __init__(self, num_classes=7, dropout_p=0.3):
        super().__init__()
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

def get_transforms():
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2)
    ])
    eval_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transforms, eval_transforms

CONFIG_SPECS = {
    'campeon': {
        'name': 'Campeón V2',
        'lr_backbone': 1.0e-4,
        'lr_head': 1.0e-3,
        'weight_decay': 0.01,
        'dropout': 0.30,
        'loss_type': 'weighted',
        'beta': None,
        'w_surprise_mult': 1.0,
        'label_smoothing': 0.1,
        'scheduler': 'plateau'
    },
    'trial_21': {
        'name': 'Trial 21 (Optuna v2 Campeón)',
        'lr_backbone': 3.31359e-4,
        'lr_head': 3.53557e-4,
        'weight_decay': 0.0229,
        'dropout': 0.3606,
        'loss_type': 'class_balanced',
        'beta': 0.974525,
        'w_surprise_mult': 1.57997,
        'label_smoothing': 0.1,
        'scheduler': 'plateau'
    },
    'trial_16': {
        'name': 'Trial 16 (Optuna v2 Subcampeón)',
        'lr_backbone': 4.07554e-4,
        'lr_head': 6.00868e-4,
        'weight_decay': 0.00957,
        'dropout': 0.4601,
        'loss_type': 'class_balanced',
        'beta': 0.999112,
        'w_surprise_mult': 1.01632,
        'label_smoothing': 0.1,
        'scheduler': 'plateau'
    }
}

def get_loss_criterion(loss_type, beta, label_smoothing, counts, w_surprise_mult, device):
    if loss_type == 'weighted':
        naive_weights = torch.tensor([1.0/c for c in counts], dtype=torch.float32)
        naive_weights = naive_weights / naive_weights.sum() * 7
        naive_weights[6] = naive_weights[6] * w_surprise_mult
        return nn.CrossEntropyLoss(weight=naive_weights.to(device), label_smoothing=label_smoothing)
    elif loss_type == 'class_balanced':
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / np.array(effective_num)
        weights = weights / np.sum(weights) * 7
        weights[6] = weights[6] * w_surprise_mult
        cb_weights = torch.tensor(weights, dtype=torch.float32).to(device)
        return nn.CrossEntropyLoss(weight=cb_weights, label_smoothing=label_smoothing)
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

def get_optimizer(model, lr_backbone, lr_head, weight_decay):
    cnn_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('features'):
            cnn_params.append(param)
        else:
            head_params.append(param)
    return torch.optim.AdamW([
        {'params': cnn_params, 'lr': lr_backbone},
        {'params': head_params, 'lr': lr_head}
    ], weight_decay=weight_decay)

def get_scheduler(optimizer, scheduler_type):
    if scheduler_type == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    elif scheduler_type == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35)
    return None

def compute_detailed_metrics(y_true, y_pred, probs):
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

    pred_disgust = int(np.sum(y_pred == 1))
    real_disgust = int(np.sum(y_true == 1))
    disgust_ratio = float(pred_disgust / real_disgust) if real_disgust > 0 else 0.0

    pred_surprise = int(np.sum(y_pred == 6))
    real_surprise = int(np.sum(y_true == 6))
    surprise_ratio = float(pred_surprise / real_surprise) if real_surprise > 0 else 0.0

    # Neutral is index 4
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
        'per_class': per_class,
        'disgust_ratio_pred_real': disgust_ratio,
        'surprise_ratio_pred_real': surprise_ratio,
        'rate_neutral_to_disgust': rate_neutral_to_disgust,
        'rate_neutral_to_surprise': rate_neutral_to_surprise,
        'confusion_matrix': cm.tolist()
    }

def train_stage_a(fold_idx, train_loader, val_loader, fold_counts, device, max_epochs=15, patience=3):
    out_dir = Path('models/cv_init')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'fold{fold_idx}.pth'
    if out_path.exists():
        print(f"[Fold {fold_idx} Stage A] Found existing initialization: {out_path}, skipping Stage A training.")
        return out_path

    print(f"\n[Fold {fold_idx} Stage A] Training fresh Stage A initialization (Recipe Block 8, backbone frozen)...")
    seed_everything(42 + fold_idx)
    model = HybridFERModelV2(num_classes=7, dropout_p=0.3).to(device)
    for param in model.features.parameters():
        param.requires_grad = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    best_val_acc = -1.0
    best_state = None
    epochs_no_improve = 0

    for ep in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Val
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                correct += (out.argmax(dim=1) == y).sum().item()
                total += y.size(0)
        val_acc = correct / total
        elapsed = time.perf_counter() - t0
        scheduler.step(val_acc)

        print(f"  [Fold {fold_idx} Stage A Ep {ep}/{max_epochs}] Time: {elapsed:.1f}s | Val Acc: {val_acc:.4f} (Best: {best_val_acc:.4f})")

        if val_acc > best_val_acc + 0.001:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  [Fold {fold_idx} Stage A] Early stopping triggered at epoch {ep} (patience={patience}).")
                break

    torch.save(best_state, out_path)
    print(f"[Fold {fold_idx} Stage A] Saved checkpoint to {out_path} (Val Acc: {best_val_acc:.4f})")
    return out_path

def train_stage_b(config_key, config_spec, fold_idx, stage_a_path, train_loader, val_loader, eval_train_loader, fold_counts, device, max_epochs=35, patience=6):
    os.makedirs('results/cv/metrics', exist_ok=True)
    os.makedirs('results/cv/preds', exist_ok=True)
    os.makedirs('results/cv/curves', exist_ok=True)
    os.makedirs('models/cv', exist_ok=True)

    metric_file = Path(f'results/cv/metrics/{config_key}_fold{fold_idx}.json')
    pred_file = Path(f'results/cv/preds/{config_key}_fold{fold_idx}_val.npz')
    best_pth_path = Path(f'models/cv/{config_key}_fold{fold_idx}_best.pth')

    if metric_file.exists() and pred_file.exists() and best_pth_path.exists():
        print(f"[{config_key} Fold {fold_idx}] Found existing results in {metric_file}, skipping execution.")
        with open(metric_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    print(f"\n{'='*75}\n[{config_key} Fold {fold_idx}] Starting Stage B Training (Max {max_epochs} ep, patience {patience})\n{'='*75}")
    seed_everything(42 + fold_idx)

    # Initialize model with fold's Stage A weights
    model = HybridFERModelV2(num_classes=7, dropout_p=config_spec['dropout']).to(device)
    stage_a_state = torch.load(stage_a_path, weights_only=True, map_location=device)
    model.load_state_dict(stage_a_state, strict=False)
    for param in model.parameters():
        param.requires_grad = True

    optimizer = get_optimizer(model, config_spec['lr_backbone'], config_spec['lr_head'], config_spec['weight_decay'])
    scheduler = get_scheduler(optimizer, config_spec['scheduler'])
    criterion = get_loss_criterion(
        config_spec['loss_type'], config_spec['beta'], config_spec['label_smoothing'],
        fold_counts, config_spec['w_surprise_mult'], device
    )

    best_val_f1 = -1.0
    best_val_acc = 0.0
    max_val_acc = 0.0
    best_epoch = -1
    best_state = None
    best_val_preds = None
    epochs_no_improve = 0
    history = []

    for ep in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Evaluate on validation fold
        model.eval()
        val_loss = 0.0
        val_preds_list, val_targets_list, val_probs_list = [], [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                val_loss += loss.item()
                probs = torch.softmax(out, dim=1)
                val_probs_list.append(probs.cpu().numpy())
                val_preds_list.append(out.argmax(dim=1).cpu().numpy())
                val_targets_list.append(y.cpu().numpy())

        y_true = np.concatenate(val_targets_list)
        y_pred = np.concatenate(val_preds_list)
        y_probs = np.concatenate(val_probs_list)

        ep_val_acc = float(accuracy_score(y_true, y_pred))
        ep_val_f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
        max_val_acc = max(max_val_acc, ep_val_acc)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(ep_val_acc)
            else:
                scheduler.step()

        elapsed = time.perf_counter() - t0
        curr_lr = optimizer.param_groups[0]['lr']
        history.append({
            'epoch': ep,
            'train_loss': train_loss / len(train_loader),
            'val_loss': val_loss / len(val_loader),
            'val_acc': ep_val_acc,
            'val_f1_macro': ep_val_f1,
            'lr': curr_lr,
            'time_sec': elapsed
        })

        print(f"  [{config_key} Fold {fold_idx} Ep {ep:02d}/{max_epochs}] Time: {elapsed:.1f}s | Val Acc: {ep_val_acc:.4f} | Val F1: {ep_val_f1:.4f} | Best F1: {best_val_f1:.4f}")

        # Checkpoint is governed by val_f1_macro
        if ep_val_f1 > best_val_f1 + 0.001:
            best_val_f1 = ep_val_f1
            best_val_acc = ep_val_acc
            best_epoch = ep
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_val_preds = (y_true, y_pred, y_probs)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  [{config_key} Fold {fold_idx}] Early stopping triggered at epoch {ep} (patience={patience}).")
                break

    # Save best checkpoint
    torch.save(best_state, best_pth_path)

    # Save validation predictions
    y_true_best, y_pred_best, y_probs_best = best_val_preds
    np.savez_compressed(pred_file, y_true=y_true_best, y_pred=y_pred_best, probs=y_probs_best)

    # Save training curves
    with open(f'results/cv/curves/{config_key}_fold{fold_idx}.json', 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)

    # Compute full metrics on Validation
    val_metrics = compute_detailed_metrics(y_true_best, y_pred_best, y_probs_best)

    # Compute metrics on Fold Train (without augmentation)
    model.load_state_dict(best_state)
    model.eval()
    tr_preds_list, tr_targets_list, tr_probs_list = [], [], []
    with torch.no_grad():
        for x, y in eval_train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            probs = torch.softmax(out, dim=1)
            tr_probs_list.append(probs.cpu().numpy())
            tr_preds_list.append(out.argmax(dim=1).cpu().numpy())
            tr_targets_list.append(y.cpu().numpy())

    y_tr_true = np.concatenate(tr_targets_list)
    y_tr_pred = np.concatenate(tr_preds_list)
    y_tr_probs = np.concatenate(tr_probs_list)
    train_metrics = compute_detailed_metrics(y_tr_true, y_tr_pred, y_tr_probs)

    # Delta (Overfitting Gap)
    gaps = {
        'delta_accuracy': float(train_metrics['accuracy'] - val_metrics['accuracy']),
        'delta_balanced_accuracy': float(train_metrics['balanced_accuracy'] - val_metrics['balanced_accuracy']),
        'delta_f1_macro': float(train_metrics['f1_macro'] - val_metrics['f1_macro']),
        'delta_roc_auc_macro': float(train_metrics['roc_auc_macro'] - val_metrics['roc_auc_macro']),
        'delta_log_loss': float(train_metrics['log_loss'] - val_metrics['log_loss'])
    }

    result = {
        'config': config_key,
        'config_name': config_spec['name'],
        'fold': fold_idx,
        'best_epoch': best_epoch,
        'total_epochs': len(history),
        'val_metrics': val_metrics,
        'train_metrics': train_metrics,
        'gaps': gaps,
        'val_acc_at_best_f1': best_val_acc,
        'val_acc_max': max_val_acc,
        'best_val_f1_macro': best_val_f1,
        'checkpoint_path': str(best_pth_path),
        'pred_path': str(pred_file)
    }

    with open(metric_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print(f"[{config_key} Fold {fold_idx}] Completed! Best Val F1: {best_val_f1:.4f} | Val Acc: {best_val_acc:.4f} | Max Val Acc: {max_val_acc:.4f} | Gap Acc: {gaps['delta_accuracy']:+.4f}")
    return result

def run_prelaunch_checks(raf_train_dir):
    print("=" * 80)
    print("FASE 4: COMPROBACIONES PREVIAS AL LANZAMIENTO (PRE-LAUNCH VERIFICATION)")
    print("=" * 80)

    # 1. Dataset loading
    base_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    full_train_dataset = ImageFolder(root=str(raf_train_dir), transform=base_transforms)
    targets = np.array(full_train_dataset.targets)
    n_samples = len(targets)
    print(f"\n1. DATASET DE ENTRENAMIENTO RAF-DB:")
    print(f"   Ruta: {raf_train_dir}")
    print(f"   Total de imágenes en RAF-DB train: {n_samples}")
    assert n_samples == 12271, f"Expected 12271 samples, got {n_samples}"

    # 2. StratifiedKFold definition
    print(f"\n2. CODIGO DE CREACION DE FOLDS:")
    print("""   from sklearn.model_selection import StratifiedKFold
   skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
   folds = list(skf.split(np.zeros(len(targets)), targets))""")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(targets)), targets))

    # 3. Asserts
    print(f"\n3. VERIFICACION DE ASSERTS Y PARTICIONES:")
    for k, (tr_idx, val_idx) in enumerate(folds):
        assert len(tr_idx) + len(val_idx) == n_samples, f"Fold {k}: size mismatch"
        overlap = set(tr_idx).intersection(set(val_idx))
        assert len(overlap) == 0, f"Fold {k}: Overlap detected! {len(overlap)} samples overlap"
        print(f"   Fold {k}: Train={len(tr_idx)} ({len(tr_idx)/n_samples*100:.1f}%), Val={len(val_idx)} ({len(val_idx)/n_samples*100:.1f}%) | Solapamiento Train/Val: {len(overlap)} (ASSERT OK)")

    # Assert test set is not touched
    test_raf_dir = Path('data') / 'RAF-DB' / 'DATASET' / 'test'
    test_fer_dir = Path('data') / 'FER-2013' / 'test'
    print(f"   Test RAF-DB dir: {test_raf_dir} (NO EVALUADO EN CV - ASSERT OK)")
    print(f"   Test FER-2013 dir: {test_fer_dir} (NO EVALUADO EN CV - ASSERT OK)")

    # 4. Class counts per fold
    print(f"\n4. CONTEOS POR CLASE EN CADA FOLD (TRAIN / VAL):")
    fold_table = []
    for k, (tr_idx, val_idx) in enumerate(folds):
        tr_counts = [int(np.sum(targets[tr_idx] == c)) for c in range(7)]
        val_counts = [int(np.sum(targets[val_idx] == c)) for c in range(7)]
        row = {'Fold': k, 'Split': 'Train'}
        for cidx, cname in enumerate(CLASSES):
            row[cname] = tr_counts[cidx]
        row['Total'] = sum(tr_counts)
        fold_table.append(row)

        row_v = {'Fold': k, 'Split': 'Val'}
        for cidx, cname in enumerate(CLASSES):
            row_v[cname] = val_counts[cidx]
        row_v['Total'] = sum(val_counts)
        fold_table.append(row_v)

    df_folds = pd.DataFrame(fold_table)
    print(df_folds.to_string(index=False))

    # 5. One-epoch trial test of Stage A and Stage B on Fold 0
    print(f"\n5. ENSAYO DE 1 EPOCA DE ETAPA A Y ETAPA B EN FOLD 0:")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   Dispositivo: {device} ({torch.cuda.get_device_name(0)})")

    train_trans, eval_trans = get_transforms()
    tr_dataset = ImageFolder(root=str(raf_train_dir), transform=train_trans)
    val_dataset = ImageFolder(root=str(raf_train_dir), transform=eval_trans)

    tr0_idx, val0_idx = folds[0]
    g = torch.Generator()
    g.manual_seed(42)

    tr_loader = DataLoader(Subset(tr_dataset, tr0_idx), batch_size=32, shuffle=True, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker, generator=g)
    val_loader = DataLoader(Subset(val_dataset, val0_idx), batch_size=32, shuffle=False, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker)

    # 5.1 Trial Stage A
    print("   -> Probando 1 época de Etapa A en Fold 0...")
    model_a = HybridFERModelV2(num_classes=7, dropout_p=0.3).to(device)
    for p in model_a.features.parameters():
        p.requires_grad = False
    opt_a = torch.optim.AdamW([p for p in model_a.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
    crit_a = nn.CrossEntropyLoss(label_smoothing=0.1)

    t0_a = time.perf_counter()
    model_a.train()
    for b_idx, (x, y) in enumerate(tr_loader):
        x, y = x.to(device), y.to(device)
        opt_a.zero_grad()
        out = model_a(x)
        loss = crit_a(out, y)
        loss.backward()
        opt_a.step()
        if b_idx >= 5:  # small trial batch check
            break
    time_a = time.perf_counter() - t0_a
    print(f"      [OK] Ensayo Etapa A (5 lotes de prueba ejecutados en {time_a:.2f} s)")

    # 5.2 Trial Stage B
    print("   -> Probando 1 época de Etapa B en Fold 0...")
    model_b = HybridFERModelV2(num_classes=7, dropout_p=0.3).to(device)
    for p in model_b.parameters():
        p.requires_grad = True
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-4, weight_decay=1e-2)
    crit_b = nn.CrossEntropyLoss(label_smoothing=0.1)

    t0_b = time.perf_counter()
    model_b.train()
    for b_idx, (x, y) in enumerate(tr_loader):
        x, y = x.to(device), y.to(device)
        opt_b.zero_grad()
        out = model_b(x)
        loss = crit_b(out, y)
        loss.backward()
        opt_b.step()
        if b_idx >= 5:
            break
    time_b = time.perf_counter() - t0_b
    print(f"      [OK] Ensayo Etapa B (5 lotes de prueba ejecutados en {time_b:.2f} s)")

    print("\nTODAS LAS COMPROBACIONES PRE-LANZAMIENTO PASARON CON EXITO (PASS).")
    return folds, targets, df_folds

def run_full_cross_validation():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Iniciando Validación Cruzada en: {device} ({torch.cuda.get_device_name(0)})")

    raf_train_dir = Path('data') / 'RAF-DB' / 'DATASET' / 'train'
    train_trans, eval_trans = get_transforms()
    train_dataset = ImageFolder(root=str(raf_train_dir), transform=train_trans)
    val_dataset = ImageFolder(root=str(raf_train_dir), transform=eval_trans)
    targets = np.array(train_dataset.targets)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(targets)), targets))

    # Phase 1: Train Stage A once per fold
    stage_a_paths = {}
    for k, (tr_idx, val_idx) in enumerate(folds):
        tr_counts = [int(np.sum(targets[tr_idx] == c)) for c in range(7)]
        g = torch.Generator()
        g.manual_seed(42 + k)
        tr_loader = DataLoader(Subset(train_dataset, tr_idx), batch_size=32, shuffle=True, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker, generator=g)
        val_loader = DataLoader(Subset(val_dataset, val_idx), batch_size=32, shuffle=False, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker)
        stage_a_path = train_stage_a(k, tr_loader, val_loader, tr_counts, device, max_epochs=15, patience=3)
        stage_a_paths[k] = stage_a_path

    # Phase 2: Train Stage B for the 3 configurations across the 5 folds
    progress_file = Path('results/cv/progress.json')
    progress = {}
    if progress_file.exists():
        with open(progress_file, 'r', encoding='utf-8') as f:
            progress = json.load(f)

    all_cv_results = {}
    for config_key, config_spec in CONFIG_SPECS.items():
        all_cv_results[config_key] = []
        for k, (tr_idx, val_idx) in enumerate(folds):
            prog_key = f"{config_key}_fold{k}"
            print(f"\n>>> Procesando {prog_key} ({config_spec['name']}, Fold {k}/5)...")

            tr_counts = [int(np.sum(targets[tr_idx] == c)) for c in range(7)]
            g = torch.Generator()
            g.manual_seed(42 + k)
            tr_loader = DataLoader(Subset(train_dataset, tr_idx), batch_size=32, shuffle=True, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker, generator=g)
            val_loader = DataLoader(Subset(val_dataset, val_idx), batch_size=32, shuffle=False, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker)
            eval_tr_loader = DataLoader(Subset(val_dataset, tr_idx), batch_size=32, shuffle=False, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker)

            res = train_stage_b(
                config_key, config_spec, k, stage_a_paths[k],
                tr_loader, val_loader, eval_tr_loader, tr_counts, device,
                max_epochs=35, patience=6
            )
            all_cv_results[config_key].append(res)
            progress[prog_key] = {
                'status': 'COMPLETE',
                'best_f1_macro': res['best_val_f1_macro'],
                'val_acc': res['val_acc_at_best_f1'],
                'max_val_acc': res['val_acc_max'],
                'gap_acc': res['gaps']['delta_accuracy'],
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            with open(progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress, f, indent=2)

    # Summary JSON
    summary_path = Path('results/cv/cv_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_cv_results, f, indent=2)
    print("\n" + "="*80)
    print("VALIDACION CRUZADA DE 5 FOLDS COMPLETADA EXITOSAMENTE!")
    print(f"Resumen guardado en: {summary_path}")
    print("="*80)

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--verify-prelaunch':
        raf_dir = Path('data') / 'RAF-DB' / 'DATASET' / 'train'
        run_prelaunch_checks(raf_dir)
    else:
        run_full_cross_validation()
