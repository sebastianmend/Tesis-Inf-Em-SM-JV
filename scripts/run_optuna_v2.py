import os
import sys
import time
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
import optuna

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

def build_fresh_hybrid_v2(model_path, device, dropout_p=0.3):
    model = HybridFERModelV2(num_classes=7, dropout_p=dropout_p).to(device)
    state = torch.load(model_path, weights_only=True, map_location=device)
    # Filter classifier weights if dropout is changed (shapes remain 1280x7)
    model.load_state_dict(state, strict=False)
    for param in model.parameters():
        param.requires_grad = True
    return model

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
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)
    return None

def get_loss_criterion(loss_type, beta, label_smoothing, counts, w_surprise_mult, device):
    if loss_type == 'weighted':
        naive_weights = torch.tensor([1.0/c for c in counts], dtype=torch.float32)
        naive_weights = naive_weights / naive_weights.sum() * 7
        # Surprise is index 6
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

def evaluate_metrics(model, val_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1_mac = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    prec_cls, rec_cls, f1_cls, _ = precision_recall_fscore_support(all_labels, all_preds, labels=range(7), zero_division=0)
    return acc, f1_mac, prec_cls, rec_cls, f1_cls, np.array(all_preds), np.array(all_labels)

def fmt_val(val, fmt="{:.4f}"):
    if val is not None:
        try:
            return fmt.format(float(val))
        except (ValueError, TypeError):
            return str(val)
    return None

def save_trials_csv(study, out_csv_path):
    rows = []
    for t in study.trials:
        row = {
            'trial_number': t.number,
            'state': t.state.name,
            'value': fmt_val(t.value),
            'is_anchor': t.user_attrs.get('is_anchor', False),
            'anchor_name': t.user_attrs.get('anchor_name', 'Exploration'),
            'seed': t.user_attrs.get('seed', 42),
            'best_epoch': t.user_attrs.get('best_epoch', None),
            'best_val_acc': fmt_val(t.user_attrs.get('best_val_acc')),
            'best_f1_macro': fmt_val(t.user_attrs.get('best_f1_macro')),
            'val_acc_ep8': fmt_val(t.user_attrs.get('val_acc_ep8')),
            'val_acc_ep12': fmt_val(t.user_attrs.get('val_acc_ep12')),
            'val_acc_ep25': fmt_val(t.user_attrs.get('val_acc_ep25')),
            'max_f1_ep8': fmt_val(t.user_attrs.get('max_f1_ep8')),
            'max_f1_ep12': fmt_val(t.user_attrs.get('max_f1_ep12')),
            'max_f1_ep25': fmt_val(t.user_attrs.get('max_f1_ep25')),
            'elapsed_seconds': fmt_val(t.user_attrs.get('elapsed_seconds'), "{:.1f}"),
        }
        # Add hyperparams
        for k, v in t.params.items():
            row[k] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv_path, index=False)

def create_objective(datasets_and_indices, counts, temp_path, device, out_csv_path):
    train_ds, val_ds, train_indices, val_indices = datasets_and_indices

    def objective(trial):
        is_anchor = trial.user_attrs.get('is_anchor', False)
        anchor_name = trial.user_attrs.get('anchor_name', 'Exploration')
        trial_seed = trial.user_attrs.get('seed', 42)

        # Search space suggestions (for enqueued anchor trials, Optuna automatically assigns enqueued values)
        lr_backbone = trial.suggest_float('lr_backbone', 1e-6, 1e-3, log=True)
        lr_head = trial.suggest_float('lr_head', 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-1, log=True)
        label_smoothing = trial.suggest_float('label_smoothing', 0.0, 0.2)
        loss_type = trial.suggest_categorical('loss_type', ['weighted', 'class_balanced'])
        beta = trial.suggest_float('beta', 0.9, 0.9999, log=True) if loss_type == 'class_balanced' else 0.99
        scheduler_type = trial.suggest_categorical('scheduler', ['plateau', 'cosine'])
        dropout = trial.suggest_float('dropout', 0.1, 0.5)
        w_surprise_mult = trial.suggest_float('w_surprise_mult', 0.5, 2.0, log=True)

        # Build model and setup with deterministic seed order
        seed_everything(trial_seed)
        model = build_fresh_hybrid_v2(temp_path, device, dropout_p=dropout)
        optimizer = get_optimizer(model, lr_backbone, lr_head, weight_decay)
        scheduler = get_scheduler(optimizer, scheduler_type)
        criterion = get_loss_criterion(loss_type, beta, label_smoothing, counts, w_surprise_mult, device)

        # Create DataLoader per trial with dedicated trial seed generator and persistent workers
        g_loader = torch.Generator().manual_seed(trial_seed)
        train_loader = DataLoader(
            Subset(train_ds, train_indices),
            batch_size=32,
            shuffle=True,
            num_workers=2,
            persistent_workers=True,
            worker_init_fn=seed_worker,
            generator=g_loader
        )
        val_loader = DataLoader(
            Subset(val_ds, val_indices),
            batch_size=32,
            shuffle=False,
            num_workers=2,
            persistent_workers=True,
            worker_init_fn=seed_worker
        )

        max_epochs = 25
        patience = 5
        stall_count = 0
        best_val_f1 = 0.0
        best_val_acc = 0.0
        best_epoch = 0
        max_accumulated_f1_macro = 0.0
        t_trial_start = time.time()

        print(f"\n{'='*70}", flush=True)
        print(f"INICIO TRIAL {trial.number:02d} | Anchor={is_anchor} ({anchor_name}) | Seed={trial_seed}", flush=True)
        print(f"Params: lr_bb={lr_backbone:.2e}, lr_head={lr_head:.2e}, wd={weight_decay:.2e}, ls={label_smoothing:.2f}, loss={loss_type}, sched={scheduler_type}, drop={dropout:.2f}, w_surp={w_surprise_mult:.2f}", flush=True)
        print(f"{'='*70}", flush=True)

        epoch_metrics = {}

        for epoch in range(max_epochs):
            model.train()
            running_loss = 0.0
            t0 = time.time()
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            elapsed_epoch = time.time() - t0

            avg_loss = running_loss / len(train_loader)
            val_acc, val_f1_mac, prec_cls, rec_cls, f1_cls, preds, y_trues = evaluate_metrics(model, val_loader, device)

            # Update scheduler
            if scheduler is not None:
                if scheduler_type == 'plateau':
                    scheduler.step(val_acc)
                else:
                    scheduler.step()

            # Track maximum accumulated F1-macro for Optuna report (A2)
            if val_f1_mac > max_accumulated_f1_macro:
                max_accumulated_f1_macro = val_f1_mac

            # Track best epoch
            if val_f1_mac > best_val_f1:
                best_val_f1 = val_f1_mac
                best_val_acc = val_acc
                best_epoch = epoch + 1
                stall_count = 0
            else:
                stall_count += 1

            epoch_metrics[epoch + 1] = {
                'val_acc': val_acc,
                'val_f1': val_f1_mac,
                'max_accumulated_f1': max_accumulated_f1_macro
            }

            # Report accumulated maximum to Optuna
            trial.report(max_accumulated_f1_macro, step=epoch)

            lr_curr = optimizer.param_groups[0]['lr']
            print(f"Trial {trial.number:02d} | Epoca {epoch+1:02d}/{max_epochs:02d} - Loss: {avg_loss:.4f} - Val Acc: {val_acc:.4f} - Val F1: {val_f1_mac:.4f} - Max Acc F1: {max_accumulated_f1_macro:.4f} - LR: {lr_curr:.2e} - T: {elapsed_epoch:.1f}s", flush=True)

            # Check pruning only for non-anchor trials (A2: n_warmup_steps=14)
            if not is_anchor and epoch >= 14:
                if trial.should_prune():
                    print(f"--> TRIAL {trial.number:02d} PODADO por MedianPruner en época {epoch+1}!", flush=True)
                    trial.set_user_attr('pruned_at_epoch', epoch + 1)
                    trial.set_user_attr('elapsed_seconds', time.time() - t_trial_start)
                    save_trials_csv(trial.study, out_csv_path)
                    raise optuna.TrialPruned()

            # Early stopping patience 5
            if stall_count >= patience:
                print(f"--> Early stopping activado en época {epoch+1} (patience={patience})", flush=True)
                break

        total_trial_time = time.time() - t_trial_start
        trial.set_user_attr('best_epoch', best_epoch)
        trial.set_user_attr('best_val_acc', best_val_acc)
        trial.set_user_attr('best_f1_macro', best_val_f1)
        trial.set_user_attr('val_acc_ep8', epoch_metrics.get(8, {}).get('val_acc', None))
        trial.set_user_attr('val_acc_ep12', epoch_metrics.get(12, {}).get('val_acc', None))
        trial.set_user_attr('val_acc_ep25', epoch_metrics.get(25, {}).get('val_acc', None))
        trial.set_user_attr('max_f1_ep8', epoch_metrics.get(8, {}).get('max_accumulated_f1', None))
        trial.set_user_attr('max_f1_ep12', epoch_metrics.get(12, {}).get('max_accumulated_f1', None))
        trial.set_user_attr('max_f1_ep25', epoch_metrics.get(25, {}).get('max_accumulated_f1', None))
        trial.set_user_attr('elapsed_seconds', total_trial_time)

        # Save incremental results to CSV immediately
        save_trials_csv(trial.study, out_csv_path)
        compute_and_save_noise_analysis(trial.study, 'results/optuna_v2/champion_replicas_noise.json')
        print(f"Fin Trial {trial.number:02d} | Mejor Epoca: {best_epoch} | Best Val Acc: {best_val_acc:.4f} | Best F1: {best_val_f1:.4f} | Tiempo Total: {total_trial_time/60:.1f}m\n", flush=True)
        return max_accumulated_f1_macro

    return objective

def compute_and_save_noise_analysis(study, out_json_path):
    # Find the 3 champion runs: seed 42, seed 1, seed 2
    champ_trials = [t for t in study.trials if t.user_attrs.get('anchor_name', '').startswith('Campeon')]
    if len(champ_trials) < 3:
        print(f"Se encontraron {len(champ_trials)} réplicas del campeón (se esperan 3 para análisis de ruido).")
        return

    records = []
    for t in champ_trials:
        records.append({
            'trial_number': t.number,
            'seed': t.user_attrs.get('seed', 42),
            'val_acc_ep8': t.user_attrs.get('val_acc_ep8'),
            'val_acc_ep12': t.user_attrs.get('val_acc_ep12'),
            'val_acc_ep25': t.user_attrs.get('val_acc_ep25'),
            'max_f1_ep8': t.user_attrs.get('max_f1_ep8'),
            'max_f1_ep12': t.user_attrs.get('max_f1_ep12'),
            'max_f1_ep25': t.user_attrs.get('max_f1_ep25'),
            'best_f1_macro': t.user_attrs.get('best_f1_macro')
        })

    def calc_stat(key):
        vals = [r[key] for r in records if r[key] is not None]
        if len(vals) == 0:
            return {'mean': None, 'std': None}
        return {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)}

    analysis = {
        'replicas': records,
        'val_acc_ep8': calc_stat('val_acc_ep8'),
        'val_acc_ep12': calc_stat('val_acc_ep12'),
        'val_acc_ep25': calc_stat('val_acc_ep25'),
        'max_f1_ep8': calc_stat('max_f1_ep8'),
        'max_f1_ep12': calc_stat('max_f1_ep12'),
        'max_f1_ep25': calc_stat('max_f1_ep25'),
        'best_f1_macro': calc_stat('best_f1_macro'),
        'relevant_difference_definition': '2 * std(best_f1_macro) de las 3 réplicas del campeón'
    }
    std_f1 = analysis['best_f1_macro']['std']
    analysis['relevant_difference_threshold'] = 2 * std_f1 if std_f1 is not None else 0.01

    import json
    with open(out_json_path, 'w', encoding='utf-8') as f:
        json.dump(analysis, f, indent=2)
    print(f"\n=== ANALISIS DE RUIDO DEL OBJETIVO GUARDADO EN {out_json_path} ===")
    print(f"Val Acc Epoca 8:  {analysis['val_acc_ep8']['mean']:.4f} ± {analysis['val_acc_ep8']['std']:.4f}")
    print(f"Val Acc Epoca 12: {analysis['val_acc_ep12']['mean']:.4f} ± {analysis['val_acc_ep12']['std']:.4f}")
    print(f"Val Acc Epoca 25: {analysis['val_acc_ep25']['mean']:.4f} ± {analysis['val_acc_ep25']['std']:.4f}")
    print(f"Max F1 Epoca 25:  {analysis['max_f1_ep25']['mean']:.4f} ± {analysis['max_f1_ep25']['std']:.4f}")
    print(f"Diferencia relevante definida (2*sigma): ±{analysis['relevant_difference_threshold']:.4f}")

def run_optuna_v2_study():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 80)
    print("FASE 3: ESTUDIO OPTUNA V2 COMPLETO (26 TRIALS = 5 ANCLAS + 21 TPE)")
    print(f"Dispositivo: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("Régimen de datos: num_workers=2, persistent_workers=True")
    print("=" * 80)

    os.makedirs('results/optuna_v2', exist_ok=True)
    out_csv_path = 'results/optuna_v2/trials.csv'
    db_path = 'sqlite:///results/optuna_v2/optuna_fase_b_v2.db'
    study_name = 'fase_b_hpo_v2'

    # Data transforms
    train_transforms_v2 = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2)
    ])

    base_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    raf_train_dir = Path('data') / 'RAF-DB' / 'DATASET' / 'train'
    train_ds = ImageFolder(root=str(raf_train_dir), transform=train_transforms_v2)
    val_ds = ImageFolder(root=str(raf_train_dir), transform=base_transforms)

    generator = torch.Generator().manual_seed(42)
    train_indices, val_indices = torch.utils.data.random_split(range(len(train_ds)), [0.8, 0.2], generator=generator)

    counts = [5741, 230, 831, 3816, 2244, 577, 1007]
    temp_path = 'models/temp_hibrido_v2.pth'

    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=14, interval_steps=2)
    sampler = optuna.samplers.TPESampler(seed=42)

    study = optuna.create_study(
        study_name=study_name,
        storage=db_path,
        load_if_exists=True,
        direction='maximize',
        pruner=pruner,
        sampler=sampler
    )

    # 1. Enqueue 5 Anchors (if fresh study)
    if len(study.trials) == 0:
        # Anchor 1: Champion Manual (Seed 42)
        study.enqueue_trial({
            'lr_backbone': 1e-4, 'lr_head': 1e-3, 'weight_decay': 0.01,
            'label_smoothing': 0.1, 'loss_type': 'weighted', 'scheduler': 'plateau',
            'dropout': 0.3, 'w_surprise_mult': 1.0
        }, user_attrs={'is_anchor': True, 'anchor_name': 'Campeon_V2_Seed42', 'seed': 42}, skip_if_exists=False)

        # Anchor 2: V1 Baseline mapped
        study.enqueue_trial({
            'lr_backbone': 1e-5, 'lr_head': 1e-4, 'weight_decay': 1e-4,
            'label_smoothing': 0.1, 'loss_type': 'weighted', 'scheduler': 'cosine',
            'dropout': 0.2, 'w_surprise_mult': 1.0
        }, user_attrs={'is_anchor': True, 'anchor_name': 'V1_Baseline_Mapped', 'seed': 42}, skip_if_exists=False)

        # Anchor 3: Old Optuna 1 Trial 2
        study.enqueue_trial({
            'lr_backbone': 8.71e-6, 'lr_head': 4.62e-4, 'weight_decay': 1e-4,
            'label_smoothing': 0.0319, 'loss_type': 'class_balanced', 'beta': 0.9293,
            'scheduler': 'cosine', 'dropout': 0.3, 'w_surprise_mult': 1.0
        }, user_attrs={'is_anchor': True, 'anchor_name': 'Optuna1_Trial2', 'seed': 42}, skip_if_exists=False)

        # Anchor 4: Champion Replica Seed 1
        study.enqueue_trial({
            'lr_backbone': 1e-4, 'lr_head': 1e-3, 'weight_decay': 0.01,
            'label_smoothing': 0.1, 'loss_type': 'weighted', 'scheduler': 'plateau',
            'dropout': 0.3, 'w_surprise_mult': 1.0
        }, user_attrs={'is_anchor': True, 'anchor_name': 'Campeon_Replica_Seed1', 'seed': 1}, skip_if_exists=False)

        # Anchor 5: Champion Replica Seed 2
        study.enqueue_trial({
            'lr_backbone': 1e-4, 'lr_head': 1e-3, 'weight_decay': 0.01,
            'label_smoothing': 0.1, 'loss_type': 'weighted', 'scheduler': 'plateau',
            'dropout': 0.3, 'w_surprise_mult': 1.0
        }, user_attrs={'is_anchor': True, 'anchor_name': 'Campeon_Replica_Seed2', 'seed': 2}, skip_if_exists=False)

    objective = create_objective((train_ds, val_ds, train_indices, val_indices), counts, temp_path, device, out_csv_path)

    # Total budget: 26 trials (5 anchors + 21 exploration)
    total_budget = 26
    finished_trials = len([t for t in study.trials if t.state.is_finished()])
    remaining_trials = max(0, total_budget - finished_trials)
    print(f"Trials finalizados previamente en DB: {finished_trials}. Trials pendientes por ejecutar: {remaining_trials}")

    if remaining_trials > 0:
        study.optimize(
            objective,
            n_trials=remaining_trials,
            catch=(torch.cuda.OutOfMemoryError,),
            callbacks=[lambda s, t: save_trials_csv(s, out_csv_path)]
        )

    # Final reports and Noise analysis
    compute_and_save_noise_analysis(study, 'results/optuna_v2/champion_replicas_noise.json')
    save_trials_csv(study, out_csv_path)

    print("\n" + "=" * 80)
    print("ESTUDIO OPTUNA V2 COMPLETADO CON EXITO")
    print(f"Mejor Trial: {study.best_trial.number}")
    print(f"Mejor Valor (Max F1-Macro): {study.best_trial.value:.4f}")
    print(f"Parámetros: {study.best_trial.params}")
    print(f"Resultados exportados a: {out_csv_path}")
    print("=" * 80)

if __name__ == '__main__':
    run_optuna_v2_study()
