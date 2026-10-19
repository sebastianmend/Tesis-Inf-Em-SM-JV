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

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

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

def evaluate_val_acc(model, val_loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs.to(device))
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels.to(device)).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0

def run_benchmarks():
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

    counts = [5741, 230, 831, 3816, 2244, 577, 1007]
    naive_weights = torch.tensor([1.0/c for c in counts], dtype=torch.float32)
    naive_weights = (naive_weights / naive_weights.sum() * 7).to(device)
    criterion = nn.CrossEntropyLoss(weight=naive_weights, label_smoothing=0.1)

    temp_path = 'models/temp_hibrido_v2.pth'

    print("\n=== 1. MEDICION DE TIEMPO POR EPOCA SEGUN NUM_WORKERS ===", flush=True)
    timing_results = {}
    for nw in [0, 2, 4]:
        seed_everything(42)
        g = torch.Generator()
        g.manual_seed(42)
        
        loader_kwargs = {
            'batch_size': 32,
            'shuffle': True,
            'num_workers': nw,
            'pin_memory': True if device.type == 'cuda' else False
        }
        if nw > 0:
            loader_kwargs['persistent_workers'] = True
            loader_kwargs['worker_init_fn'] = seed_worker
            loader_kwargs['generator'] = g

        train_loader = DataLoader(train_subset, **loader_kwargs)
        model = build_fresh_hybrid_v2(temp_path, device)
        optimizer = get_discriminative_optimizer(model)

        model.train()
        torch.cuda.synchronize()
        t0 = time.time()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(inputs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        torch.cuda.synchronize()
        t1 = time.time()
        elapsed = t1 - t0
        timing_results[nw] = elapsed
        print(f"num_workers = {nw}: Tiempo de 1 epoca = {elapsed:.2f} s | Loss: {running_loss/len(train_loader):.4f}", flush=True)

    print("\n=== 2. PRUEBA DE REPRODUCIBILIDAD (2 CORRIDAS DE 1 EPOCA) ===", flush=True)
    # Compare reproducibility for workers=0 and the best workers > 0
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False, num_workers=0)
    
    reproducibility_results = {}
    for test_nw in [0, 2]:
        val_acc_runs = []
        for run_id in [1, 2]:
            seed_everything(42)
            g = torch.Generator()
            g.manual_seed(42)
            loader_kwargs = {
                'batch_size': 32,
                'shuffle': True,
                'num_workers': test_nw,
                'pin_memory': True if device.type == 'cuda' else False
            }
            if test_nw > 0:
                loader_kwargs['persistent_workers'] = True
                loader_kwargs['worker_init_fn'] = seed_worker
                loader_kwargs['generator'] = g

            train_loader = DataLoader(train_subset, **loader_kwargs)
            model = build_fresh_hybrid_v2(temp_path, device)
            optimizer = get_discriminative_optimizer(model)

            seed_everything(42)
            model.train()
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                out = model(inputs)
                loss = criterion(out, labels)
                loss.backward()
                optimizer.step()

            val_acc = evaluate_val_acc(model, val_loader, device)
            val_acc_runs.append(val_acc)
            print(f"Workers = {test_nw} | Corrida {run_id}: Val Acc = {val_acc:.6f} (Ref histórica: 0.4845)", flush=True)

        delta = abs(val_acc_runs[0] - val_acc_runs[1])
        reproducibility_results[test_nw] = {
            'run1': val_acc_runs[0],
            'run2': val_acc_runs[1],
            'delta': delta,
            'passed': delta <= 0.002
        }
        print(f"Workers = {test_nw} | Delta: {delta:.6f} | Tolerancia <= 0.002: {'PASS' if delta <= 0.002 else 'FAIL'}\n", flush=True)

    return timing_results, reproducibility_results

if __name__ == '__main__':
    run_benchmarks()
