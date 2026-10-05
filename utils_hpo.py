import random, os, json, gc, time
import numpy as np
import torch, torch.nn as nn, torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from PIL import Image
from pathlib import Path
import psutil

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ram_checkpoint(label):
    process = psutil.Process(os.getpid())
    mb = process.memory_info().rss / (1024 ** 2)
    status = "✅ OK" if mb < 2048 else "🔴 EXCEDE LÍMITE"
    
    vram_msg = ""
    if torch.cuda.is_available():
        alloc_vram = torch.cuda.memory_allocated() / (1024 ** 2)
        max_alloc_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
        vram_msg = f" | VRAM: {alloc_vram:.2f} MB (Max: {max_alloc_vram:.2f} MB)"
        
    print(f"[RAM CHECKPOINT · {label}] CPU: {mb:.2f} MB / 2048 MB {vram_msg} — {status}")
    return mb

def evaluate_model(model, test_loader, dataset_name):
    from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score, precision_score, recall_score
    model.eval()
    all_preds, all_labels = [], []
    start_time = time.time()
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            if hasattr(outputs, 'logits'): outputs = outputs.logits
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            del inputs, outputs, preds
    total_time = time.time() - start_time
    latencia_ms = (total_time / len(test_loader.dataset)) * 1000
    
    acc = accuracy_score(all_labels, all_preds)
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_wei = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    mcc = matthews_corrcoef(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)
    
    print(f"[{dataset_name}] -> Acc: {acc:.4f} | Bal-Acc: {bal_acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1-Mac: {f1_macro:.4f} | F1-Wei: {f1_wei:.4f} | MCC: {mcc:.4f} | Kappa: {kappa:.4f} | Latencia: {latencia_ms:.2f} ms/img")
    return acc, f1_macro, f1_wei, latencia_ms

def evaluate_val_acc(model, val_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs.to(device))
            if hasattr(outputs, 'logits'): outputs = outputs.logits
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels.to(device)).sum().item()
            total += labels.size(0)
    return correct / total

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

def build_dataloaders():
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
    
    class_counts_ft = [train_ds.targets[i] for i in train_subset_indices]
    
    return train_loader, val_loader, class_counts_ft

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
    for param in model.parameters(): param.requires_grad = True
    return model

def get_discriminative_optimizer(model, lr_backbone, lr_head):
    cnn_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad: continue
        if name.startswith('features'): cnn_params.append(param)
        else: head_params.append(param)
    return torch.optim.AdamW([
        {'params': cnn_params, 'lr': lr_backbone},
        {'params': head_params, 'lr': lr_head}
    ])

def compute_class_balanced_weights(dataset_targets, beta=0.999):
    from collections import Counter
    counts = Counter(dataset_targets)
    num_classes = len(counts)
    weights = []
    for i in range(num_classes):
        effective_num = 1.0 - (beta ** counts[i])
        weights.append((1.0 - beta) / effective_num)
    weights = torch.tensor(weights, dtype=torch.float32)
    return (weights / weights.sum() * num_classes).to(device)

def train_one_epoch(model, train_loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        if hasattr(outputs, 'logits'): outputs = outputs.logits
        loss = criterion(outputs, labels)
        loss.backward(); optimizer.step()
        running_loss += loss.item()
        del inputs, labels, outputs, loss
    
    torch.cuda.empty_cache(); gc.collect()
    return running_loss / len(train_loader)

def compute_disgust_f1(model, val_loader):
    model.eval()
    all_preds, all_labels = [], []
    from sklearn.metrics import classification_report
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs.to(device))
            if hasattr(outputs, 'logits'): outputs = outputs.logits
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
    return report.get('1', report.get('disgust', {})).get('f1-score', 0)
