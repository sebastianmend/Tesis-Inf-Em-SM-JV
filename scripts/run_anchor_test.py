import os
import sys
import time
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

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

def build_fresh_hybrid_v2(model_path):
    model = HybridFERModelV2(num_classes=7).to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
    for param in model.parameters():
        param.requires_grad = True
    return model

def get_discriminative_optimizer(model):
    cnn_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('features'):
            cnn_params.append(param)
        else:
            head_params.append(param)
    return torch.optim.AdamW([
        {'params': cnn_params, 'lr': 1e-4},
        {'params': head_params, 'lr': 1e-3}
    ])

def evaluate_val_acc(model, val_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs.to(device))
            if hasattr(outputs, 'logits'):
                outputs = outputs.logits
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels.to(device)).sum().item()
            total += labels.size(0)
    return correct / total

def run_anchor():
    print("=== FASE 3.5: PRUEBA DE ANCLA DEL CAMPEON (12 EPOCAS) ===")
    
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

    base_dir = Path('data')
    raf_train_dir = base_dir / 'RAF-DB' / 'DATASET' / 'train'
    
    train_ds = ImageFolder(root=str(raf_train_dir), transform=train_transforms_v2)
    val_ds = ImageFolder(root=str(raf_train_dir), transform=base_transforms)
    
    generator = torch.Generator().manual_seed(42)
    train_subset_indices, val_subset_indices = torch.utils.data.random_split(range(len(train_ds)), [0.8, 0.2], generator=generator)
    
    train_subset = torch.utils.data.Subset(train_ds, train_subset_indices)
    val_subset = torch.utils.data.Subset(val_ds, val_subset_indices)
    
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False, num_workers=0, pin_memory=False)
    
    counts = [5741, 230, 831, 3816, 2244, 577, 1007]
    naive_weights = torch.tensor([1.0/c for c in counts], dtype=torch.float32)
    naive_weights = (naive_weights / naive_weights.sum() * 7).to(device)
    
    temp_path = 'models/temp_hibrido_v2.pth'
    model_ft = build_fresh_hybrid_v2(temp_path)
    opt_ft = get_discriminative_optimizer(model_ft)
    criterion_ft = torch.nn.CrossEntropyLoss(weight=naive_weights, label_smoothing=0.1)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_ft, mode='max', patience=2, factor=0.5)
    
    # Val references from Bloque 10c for epochs 1 to 12
    val_refs = [0.4845, 0.4401, 0.4120, 0.4662, 0.4992, 0.5086, 0.5497, 0.6129, 0.5636, 0.6280, 0.6023, 0.6247]
    
    seed_everything(42)
    
    max_epochs = 12
    patience = 6
    stall_count = 0
    best_val_acc = 0.0
    
    epoch_results = []
    epoch_times = []
    
    for epoch in range(max_epochs):
        model_ft.train()
        running_loss = 0.0
        start_time = time.time()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            opt_ft.zero_grad()
            outputs = model_ft(inputs)
            if hasattr(outputs, 'logits'):
                outputs = outputs.logits
            loss = criterion_ft(outputs, labels)
            loss.backward()
            opt_ft.step()
            running_loss += loss.item()
            
        elapsed = time.time() - start_time
        epoch_times.append(elapsed)
        avg_loss = running_loss / len(train_loader)
        val_acc = evaluate_val_acc(model_ft, val_loader)
        scheduler.step(val_acc)
        
        ref = val_refs[epoch]
        delta = val_acc - ref
        reproduced = abs(delta) <= 0.01
        
        lr_curr = opt_ft.param_groups[0]['lr']
        print(f"Epoca {epoch+1:02d}/{max_epochs:02d} - Train Loss: {avg_loss:.4f} - Val Acc: {val_acc:.4f} (Ref: {ref:.4f}, Delta: {delta:+.4f}) - LR: {lr_curr:.6f} - Tiempo: {elapsed:.1f}s - {'OK' if reproduced else 'DESVIO'}", flush=True)
        
        epoch_results.append({
            'epoch': epoch + 1,
            'train_loss': float(avg_loss),
            'val_acc': float(val_acc),
            'ref_val_acc': float(ref),
            'delta': float(delta),
            'reproduced_tol_001': bool(reproduced),
            'lr': float(lr_curr),
            'time_sec': float(elapsed)
        })
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            stall_count = 0
            torch.save(model_ft.state_dict(), 'models/temp_anchor_best.pth')
        else:
            stall_count += 1
            if stall_count >= patience:
                print(f"Early stopping at epoch {epoch+1}", flush=True)
                break
                
    avg_sec_per_epoch = float(np.mean(epoch_times))
    print(f"\n--- RESUMEN ANCLA 3.5 ---")
    print(f"Tiempo promedio por epoca (Etapa B fine-tuning): {avg_sec_per_epoch:.2f} s")
    
    # 3.0 Estimacion de tiempos:
    # 40 trials de Optuna v2: cada trial corre hasta 12 epocas con proxy y early stopping (promedio ~8-10 epocas).
    # 3 anclas corren sin poda.
    # Total de epocas estimadas en Optuna v2 = 40 trials * ~8 epocas = 320 epocas.
    # A avg_sec_per_epoch segundos:
    est_optuna_hours = (320 * avg_sec_per_epoch) / 3600.0
    print(f"Estimacion Optuna v2 (40 trials, ~8 epocas/trial): {est_optuna_hours:.2f} horas")
    
    os.makedirs('results', exist_ok=True)
    out_dict = {
        'hardware': {
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            'num_workers': 0,
            'batch_size': 32
        },
        'avg_sec_per_epoch_stage_b': avg_sec_per_epoch,
        'estimated_optuna_v2_hours': est_optuna_hours,
        'epochs': epoch_results,
        'all_reproduced': all(r['reproduced_tol_001'] for r in epoch_results)
    }
    
    with open('results/anchor_test_results.json', 'w') as f:
        json.dump(out_dict, f, indent=2)
    print("Guardado results/anchor_test_results.json", flush=True)

if __name__ == '__main__':
    run_anchor()
