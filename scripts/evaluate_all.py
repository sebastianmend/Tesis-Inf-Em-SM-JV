import os
import json
import time
import torch
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import torch.nn as nn
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    matthews_corrcoef, cohen_kappa_score, log_loss, roc_auc_score,
    average_precision_score
)
from sklearn.preprocessing import label_binarize

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class HybridFERModelV1(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.cnn = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = self.cnn.features
        encoder_layer = nn.TransformerEncoderLayer(d_model=1280, nhead=8, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(1280, num_classes))
        
    def forward(self, x):
        x = self.features(x)
        B, C, H, W = x.shape
        x = x.view(B, C, H*W).permute(0, 2, 1)
        x = self.transformer(x)
        x = x.mean(dim=1) 
        return self.classifier(x)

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

def ece_score(y_true, y_prob, n_bins=15):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = predictions == y_true
    ece = np.zeros(1)
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return float(ece[0])

def evaluate(model_name, model, dataloader, part_name):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    
    # Warmup and latency measurement
    warmup_iters = 20
    measuring_iters = min(200, len(dataloader))
    latencies = []
    
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(dataloader):
            inputs = inputs.to(device)
            
            torch.cuda.synchronize()
            t0 = time.time()
            outputs = model(inputs)
            torch.cuda.synchronize()
            t1 = time.time()
            
            if i >= warmup_iters and i < warmup_iters + measuring_iters:
                latencies.append((t1 - t0) / inputs.size(0))
            
            if hasattr(outputs, 'logits'): outputs = outputs.logits
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Save NPZ
    os.makedirs('results/preds', exist_ok=True)
    np.savez(f'results/preds/{model_name}_{part_name}.npz', y_true=all_labels, y_pred=all_preds, probs=all_probs)
    
    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    
    prec_cls, rec_cls, f1_cls, _ = precision_recall_fscore_support(all_labels, all_preds, labels=range(7), zero_division=0)
    prec_mac, rec_mac, f1_mac, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
    prec_wei, rec_wei, f1_wei, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
    
    mcc = matthews_corrcoef(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)
    ll = log_loss(all_labels, all_probs)
    
    labels_bin = label_binarize(all_labels, classes=range(7))
    # Remove the try/except block that suppressed the error
    roc_cls = roc_auc_score(labels_bin, all_probs, average=None, multi_class='ovr')
    roc_mac = roc_auc_score(labels_bin, all_probs, average='macro', multi_class='ovr')
    roc_wei = roc_auc_score(labels_bin, all_probs, average='weighted', multi_class='ovr')
        
    pr_cls = average_precision_score(labels_bin, all_probs, average=None)
    pr_mac = average_precision_score(labels_bin, all_probs, average='macro')
        
    ece = ece_score(all_labels, all_probs)
    
    # Calculate Latency Batch 1
    latencies_b1 = []
    # Create a batch 1 loader for latency
    from torch.utils.data import DataLoader, Subset
    b1_loader = DataLoader(Subset(dataloader.dataset, range(min(50, len(dataloader.dataset)))), batch_size=1)
    with torch.no_grad():
        for i, (inputs, _) in enumerate(b1_loader):
            inputs = inputs.to(device)
            if i < 10:
                _ = model(inputs)
                continue
            torch.cuda.synchronize()
            t0 = time.time()
            _ = model(inputs)
            torch.cuda.synchronize()
            t1 = time.time()
            latencies_b1.append((t1 - t0))
            
    lat_median_b32 = np.median(latencies) * 1000 if latencies else 0.0
    lat_p95_b32 = np.percentile(latencies, 95) * 1000 if latencies else 0.0
    lat_median_b1 = np.median(latencies_b1) * 1000 if latencies_b1 else 0.0
    lat_p95_b1 = np.percentile(latencies_b1, 95) * 1000 if latencies_b1 else 0.0
    
    metrics = {
        'accuracy': float(acc),
        'balanced_accuracy': float(bal_acc),
        'precision': {'class': prec_cls.tolist(), 'macro': float(prec_mac), 'weighted': float(prec_wei)},
        'recall': {'class': rec_cls.tolist(), 'macro': float(rec_mac), 'weighted': float(rec_wei)},
        'f1': {'class': f1_cls.tolist(), 'macro': float(f1_mac), 'weighted': float(f1_wei)},
        'mcc': float(mcc),
        'kappa': float(kappa),
        'log_loss': float(ll),
        'roc_auc_ovr': {'class': roc_cls.tolist(), 'macro': float(roc_mac), 'weighted': float(roc_wei)},
        'auc_pr': {'class': pr_cls.tolist(), 'macro': float(pr_mac)},
        'ece': float(ece),
        'latency_ms': {
            'batch32_median': float(lat_median_b32), 'batch32_p95': float(lat_p95_b32),
            'batch1_median': float(lat_median_b1), 'batch1_p95': float(lat_p95_b1)
        }
    }
    
    os.makedirs('results/metrics', exist_ok=True)
    with open(f'results/metrics/{model_name}_{part_name}.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print(f"[{model_name} | {part_name}] Acc: {acc:.4f}, F1-Mac: {f1_mac:.4f}, Latency(b32): {lat_median_b32:.2f}ms, Latency(b1): {lat_median_b1:.2f}ms")
    return metrics

if __name__ == "__main__":
    base_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    base_dir = Path('data')
    full_train_ds = datasets.ImageFolder(root=str(base_dir/'RAF-DB'/'DATASET'/'train'), transform=base_transforms)
    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = torch.utils.data.random_split(full_train_ds, [0.8, 0.2], generator=generator)
    
    loaders = {
        'Train': DataLoader(train_subset, batch_size=32, shuffle=False, num_workers=2, persistent_workers=True),
        'Val': DataLoader(val_subset, batch_size=32, shuffle=False, num_workers=2, persistent_workers=True),
        'Test-RAF': DataLoader(datasets.ImageFolder(root=str(base_dir/'RAF-DB'/'DATASET'/'test'), transform=base_transforms), batch_size=32, shuffle=False, num_workers=2, persistent_workers=True),
        'Test-FER': DataLoader(datasets.ImageFolder(root=str(base_dir/'FER-2013'/'test'), transform=base_transforms), batch_size=32, shuffle=False, num_workers=2, persistent_workers=True)
    }
    
    models = {
        'V1': (HybridFERModelV1(), 'models/best_hybrid_model.pth'),
        'V2': (HybridFERModelV2(), 'models/best_ft_hibrido_v2.pth'),
        'Optuna2': (HybridFERModelV2(), 'models/best_ft_hibrido_v2_optuna.pth')
    }
    
    for m_name, (model, path) in models.items():
        if not os.path.exists(path):
            print(f"Model file {path} not found. Skipping {m_name}.")
            continue
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.to(device)
        for p_name, loader in loaders.items():
            evaluate(m_name, model, loader, p_name)
    
    print("Done.")
