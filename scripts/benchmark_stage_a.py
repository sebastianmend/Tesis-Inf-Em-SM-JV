import time
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
import numpy as np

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

def seed_worker(worker_id):
    np.random.seed(42 + worker_id)

def measure_stage_a():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo para benchmark de Etapa A: {device} ({torch.cuda.get_device_name(0)})")
    
    from pathlib import Path
    raf_train_dir = Path('data') / 'RAF-DB' / 'DATASET' / 'train'
    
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
    
    train_dataset = ImageFolder(root=str(raf_train_dir), transform=train_transforms_v2)
    val_dataset = ImageFolder(root=str(raf_train_dir), transform=base_transforms)
    
    np.random.seed(42)
    indices = np.random.permutation(len(train_dataset))
    split = int(0.8 * len(train_dataset))
    train_indices, val_indices = indices[:split], indices[split:]
    
    g = torch.Generator()
    g.manual_seed(42)
        
    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=32,
        shuffle=True,
        num_workers=2,
        persistent_workers=True,
        worker_init_fn=seed_worker,
        generator=g
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_indices),
        batch_size=32,
        shuffle=False,
        num_workers=2,
        persistent_workers=True,
        worker_init_fn=seed_worker
    )
    
    model = HybridFERModelV2(num_classes=7).to(device)
    # Stage A: Backbone frozen, only transformer and classifier have requires_grad=True
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    print("\n=== INICIANDO MEDICION EMPIRICA DE ETAPA A (num_workers=2) ===")
    times = []
    
    for epoch in range(2):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        elapsed_train = time.perf_counter() - t0
        
        # Validation timing
        model.eval()
        t_val0 = time.perf_counter()
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        elapsed_val = time.perf_counter() - t_val0
        total_epoch_time = elapsed_train + elapsed_val
        times.append(total_epoch_time)
        val_acc = correct / total
        print(f"  Epoca {epoch+1}: Train={elapsed_train:.2f}s, Val={elapsed_val:.2f}s, Total={total_epoch_time:.2f}s | Val Acc={val_acc:.4f}")
        
    avg_time = sum(times) / len(times)
    print(f"\nResultado Empírico: Tiempo medio medido por época en Etapa A (workers=2): {avg_time:.2f} s")

if __name__ == '__main__':
    measure_stage_a()
