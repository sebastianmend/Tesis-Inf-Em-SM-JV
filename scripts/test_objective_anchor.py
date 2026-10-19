import os
import sys
import time
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, f1_score
import optuna

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class HybridFERModelV2(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1).features
        for param in self.features.parameters():
            param.requires_grad = False
        self.pos_embedding = nn.Parameter(torch.zeros(1, 49, 1280))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=1280, nhead=8, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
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

def build_fresh_hybrid_v2(model_path, device):
    model = HybridFERModelV2(num_classes=7).to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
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
        {'params': cnn_params, 'lr': lr_backbone, 'weight_decay': weight_decay},
        {'params': head_params, 'lr': lr_head, 'weight_decay': weight_decay}
    ])

def get_scheduler(optimizer, scheduler_type):
    if scheduler_type == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)
    elif scheduler_type == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)
    return None

def get_loss_criterion(loss_type, beta, label_smoothing, counts, device):
    if loss_type == 'weighted':
        naive_weights = torch.tensor([1.0/c for c in counts], dtype=torch.float32)
        naive_weights = (naive_weights / naive_weights.sum() * len(counts)).to(device)
        return nn.CrossEntropyLoss(weight=naive_weights, label_smoothing=label_smoothing)
    elif loss_type == 'class_balanced':
        effective_num = 1.0 - np.power(beta, counts)
        cb_weights = (1.0 - beta) / np.array(effective_num)
        cb_weights = cb_weights / np.sum(cb_weights) * len(counts)
        cb_weights = torch.tensor(cb_weights, dtype=torch.float32).to(device)
        return nn.CrossEntropyLoss(weight=cb_weights, label_smoothing=label_smoothing)
    else:
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

def evaluate_metrics(model, val_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs.to(device))
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1_mac = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return float(acc), float(f1_mac)

def create_objective(data_loaders, counts, temp_path, device, is_test_run=True):
    train_loader, val_loader = data_loaders
    val_refs = [0.4845, 0.4401, 0.4120, 0.4662] # Referencia Bloque 10c épocas 1-4

    def objective(trial):
        # Hyperparameter search space
        lr_backbone = trial.suggest_float('lr_backbone', 1e-5, 3e-4, log=True)
        lr_head = trial.suggest_float('lr_head', 3e-4, 3e-3, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-4, 1e-1, log=True)
        label_smoothing = trial.suggest_float('label_smoothing', 0.0, 0.15)
        loss_type = trial.suggest_categorical('loss_type', ['weighted', 'class_balanced'])
        
        beta = 0.999
        if loss_type == 'class_balanced':
            beta = trial.suggest_float('beta', 0.99, 0.9999)
            
        scheduler_type = trial.suggest_categorical('scheduler', ['plateau', 'cosine', 'none'])

        # Check if anchor trial
        is_anchor = trial.user_attrs.get('is_anchor', False) or trial.number == 0

        # Build model and setup
        model = build_fresh_hybrid_v2(temp_path, device)
        optimizer = get_optimizer(model, lr_backbone, lr_head, weight_decay)
        scheduler = get_scheduler(optimizer, scheduler_type)
        criterion = get_loss_criterion(loss_type, beta, label_smoothing, counts, device)
        seed_everything(42)

        max_epochs = 4 if is_test_run else 25
        patience = 5
        stall_count = 0
        best_val_f1 = 0.0
        max_accumulated_f1_macro = 0.0

        print(f"\n--- INICIO TRIAL {trial.number} (Anchor={is_anchor}) ---", flush=True)
        print(f"Params: lr_bb={lr_backbone:.2e}, lr_head={lr_head:.2e}, wd={weight_decay:.2e}, ls={label_smoothing:.2f}, loss={loss_type}, sched={scheduler_type}", flush=True)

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
            elapsed = time.time() - t0

            avg_loss = running_loss / len(train_loader)
            val_acc, val_f1_mac = evaluate_metrics(model, val_loader, device)

            # Update scheduler
            if scheduler is not None:
                if scheduler_type == 'plateau':
                    scheduler.step(val_acc)
                else:
                    scheduler.step()

            # Track maximum accumulated F1-macro for Optuna report (A2)
            if val_f1_mac > max_accumulated_f1_macro:
                max_accumulated_f1_macro = val_f1_mac

            # Report accumulated maximum to Optuna
            trial.report(max_accumulated_f1_macro, step=epoch)

            # Check pruning only for non-anchor trials
            if not is_anchor and epoch >= 14:
                if trial.should_prune():
                    print(f"Trial {trial.number} PRUNED at epoch {epoch+1}", flush=True)
                    raise optuna.TrialPruned()

            ref = val_refs[epoch] if epoch < len(val_refs) else 0.0
            delta = val_acc - ref
            lr_curr = optimizer.param_groups[0]['lr']
            print(f"Trial {trial.number} | Epoca {epoch+1:02d}/{max_epochs:02d} - Train Loss: {avg_loss:.4f} - Val Acc: {val_acc:.4f} (Ref: {ref:.4f}, Delta: {delta:+.4f}) - Val F1: {val_f1_mac:.4f} - Max F1 Acc: {max_accumulated_f1_macro:.4f} - LR: {lr_curr:.6f} - Tiempo: {elapsed:.1f}s", flush=True)

        return max_accumulated_f1_macro

    return objective

def run_test_objective_anchor():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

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

    train_subset = Subset(train_ds, train_indices)
    val_subset = Subset(val_ds, val_indices)

    # Use workers=0 for exact bit-level alignment with Bloque 10c reference
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False, num_workers=0)

    counts = [5741, 230, 831, 3816, 2244, 577, 1007]
    temp_path = 'models/temp_hibrido_v2.pth'

    # Configure pruner per A2: MedianPruner(n_startup_trials=8, n_warmup_steps=14, interval_steps=2)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=14, interval_steps=2)
    sampler = optuna.samplers.TPESampler(seed=42)
    
    study = optuna.create_study(direction='maximize', pruner=pruner, sampler=sampler)

    # Enqueue Champion Anchor (A5)
    champion_params = {
        'lr_backbone': 1e-4,
        'lr_head': 1e-3,
        'weight_decay': 0.01,
        'label_smoothing': 0.1,
        'loss_type': 'weighted',
        'scheduler': 'plateau'
    }
    study.enqueue_trial(champion_params, user_attrs={'is_anchor': True, 'anchor_name': 'Campeon_V2'})

    print("=== FASE 3: PRUEBA DE ANCLA DEL CAMPEON VIA OBJECTIVE() REAL CON ENQUEUE_TRIAL (4 EPOCAS) ===", flush=True)
    objective = create_objective((train_loader, val_loader), counts, temp_path, device, is_test_run=True)
    study.optimize(objective, n_trials=1)

    print("\n--- RESULTADO DE LA EJECUCION DE ANCLA VIA OPTUNA ---", flush=True)
    trial = study.best_trial
    print(f"Trial {trial.number} finalizado exitosamente. Mejor F1-Macro acumulado reportado: {trial.value:.4f}")
    print("Hyperparámetros evaluados:")
    for k, v in trial.params.items():
        print(f"  {k}: {v}")

if __name__ == '__main__':
    run_test_objective_anchor()
