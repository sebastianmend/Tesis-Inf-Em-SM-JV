import os
import sys
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

class HybridFERModelV2(nn.Module):
    def __init__(self, num_classes=7, dropout_p=0.3):
        super().__init__()
        import torchvision
        self.features = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1).features
        self.pos_embedding = nn.Parameter(torch.zeros(1, 49, 1280))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=1280, nhead=8, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.classifier = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(1280, num_classes))

    def forward(self, x):
        x = self.features(x)
        B, C, H, W = x.shape
        x = x.view(B, C, H*W).permute(0, 2, 1)
        x = x + self.pos_embedding
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)

def get_base_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def apply_occlusion(tensor_batch, occlusion_type):
    # tensor_batch shape: [B, 3, 224, 224]
    # mean value after normalization is 0.0
    x = tensor_batch.clone()
    if occlusion_type == 'none':
        return x
    elif occlusion_type == 'bottom': # filas 150-224 (boca)
        x[:, :, 150:224, :] = 0.0
    elif occlusion_type == 'middle': # filas 75-150 (nariz / ojos)
        x[:, :, 75:150, :] = 0.0
    elif occlusion_type == 'top': # filas 0-75 (cejas / frente)
        x[:, :, 0:75, :] = 0.0
    return x

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=== PRUEBA DE OCLUSIÓN (HIPÓTESIS DE LA BOCA ABIERTA) ===")

    model_path = Path('models/best_ft_hibrido_v2.pth')
    if not model_path.exists():
        print(f"Error: {model_path} no existe.")
        return

    model = HybridFERModelV2().to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
    model.eval()

    raf_test_ds = ImageFolder(root='data/RAF-DB/DATASET/test', transform=get_base_transforms())
    test_loader = DataLoader(raf_test_ds, batch_size=64, shuffle=False, num_workers=2)

    occlusion_types = ['none', 'bottom', 'middle', 'top']
    results = {}

    for occ in occlusion_types:
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for x, y in test_loader:
                x_occ = apply_occlusion(x, occ).to(device)
                out = model(x_occ)
                pred = out.argmax(dim=1).cpu().numpy()
                all_preds.extend(pred)
                all_labels.extend(y.numpy())

        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)

        acc = float(accuracy_score(y_true, y_pred))
        prec, rec, f1, supp = precision_recall_fscore_support(y_true, y_pred, labels=range(7), zero_division=0)

        # Surprise (idx 6)
        surp_real = int(np.sum(y_true == 6))
        surp_pred = int(np.sum(y_pred == 6))
        surp_ratio = float(surp_pred / surp_real) if surp_real > 0 else 0.0

        # Disgust (idx 1)
        disg_real = int(np.sum(y_true == 1))
        disg_pred = int(np.sum(y_pred == 1))
        disg_ratio = float(disg_pred / disg_real) if disg_real > 0 else 0.0

        results[occ] = {
            'accuracy': acc,
            'surprise': {
                'precision': float(prec[6]),
                'recall': float(rec[6]),
                'f1': float(f1[6]),
                'pred_count': surp_pred,
                'real_count': surp_real,
                'pred_real_ratio': surp_ratio
            },
            'disgust': {
                'precision': float(prec[1]),
                'recall': float(rec[1]),
                'f1': float(f1[1]),
                'pred_count': disg_pred,
                'real_count': disg_real,
                'pred_real_ratio': disg_ratio
            },
            'pred_distribution': {CLASSES[i]: int(np.sum(y_pred == i)) for i in range(7)}
        }
        print(f"Oclusión '{occ:<7}': Acc: {acc*100:.2f}% | Surprise Rec: {rec[6]*100:.2f}% | Surp Pred/Real: {surp_ratio:.3f} | Disgust Rec: {rec[1]*100:.2f}%")

    out_path = Path('results/fase2/occlusion_test_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"\nResultados guardados en: {out_path}")

if __name__ == '__main__':
    main()
