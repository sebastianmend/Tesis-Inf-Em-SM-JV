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
    confusion_matrix, precision_recall_fscore_support, roc_auc_score
)
from sklearn.preprocessing import label_binarize

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

class HybridFERModelV2(nn.Module):
    def __init__(self, num_classes=7, dropout_p=0.3606):
        super().__init__()
        import torchvision
        self.features = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1).features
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

def compute_metrics(y_true, y_pred, probs):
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

    real_disgust = int(np.sum(y_true == 1))
    pred_disgust = int(np.sum(y_pred == 1))
    disgust_ratio = float(pred_disgust / real_disgust) if real_disgust > 0 else 0.0

    real_surprise = int(np.sum(y_true == 6))
    pred_surprise = int(np.sum(y_pred == 6))
    surprise_ratio = float(pred_surprise / real_surprise) if real_surprise > 0 else 0.0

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
        'disgust_ratio_pred_real': disgust_ratio,
        'surprise_ratio_pred_real': surprise_ratio,
        'rate_neutral_to_disgust': rate_neutral_to_disgust,
        'rate_neutral_to_surprise': rate_neutral_to_surprise,
        'per_class': per_class,
        'confusion_matrix': cm.tolist()
    }

def evaluate_model_on_loader(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            prob = torch.softmax(out, dim=1).cpu().numpy()
            pred = np.argmax(prob, axis=1)
            all_preds.extend(pred)
            all_labels.extend(y.numpy())
            all_probs.extend(prob)
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== ENTRENAMIENTO DEL MODELO FINAL GANADOR (TRIAL 21 SEED 42) ===")
    print(f"Dispositivo: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Dataset y splits estándar seed 42
    data_dir = Path('data/RAF-DB/DATASET/train')
    raw_train_ds = ImageFolder(root=str(data_dir))
    n_total = len(raw_train_ds)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train

    gen = torch.Generator().manual_seed(42)
    train_idx, val_idx = torch.utils.data.random_split(range(n_total), [n_train, n_val], generator=gen)
    train_indices = list(train_idx)
    val_indices = list(val_idx)

    train_labels = [raw_train_ds.targets[i] for i in train_indices]
    counts = [train_labels.count(c) for c in range(7)]
    print(f"Total imágenes train split (80%): {n_train} | Conteos reales: {counts}")
    print(f"Total imágenes val split (20%): {n_val}")

    train_ds = Subset(ImageFolder(root=str(data_dir), transform=get_train_transforms()), train_indices)
    val_ds = Subset(ImageFolder(root=str(data_dir), transform=get_eval_transforms()), val_indices)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, persistent_workers=True)

    # 2. Configuración Trial 21
    cfg = {
        'lr_backbone': 3.31359e-4,
        'lr_head': 3.53557e-4,
        'weight_decay': 0.0229,
        'dropout': 0.3606,
        'loss_type': 'class_balanced',
        'beta': 0.974525,
        'w_surprise_mult': 1.57997,
        'label_smoothing': 0.1,
        'max_epochs': 35,
        'patience': 6
    }

    # 3. Función de pérdida Class-Balanced Loss
    effective_num = 1.0 - np.power(cfg['beta'], counts)
    weights = (1.0 - cfg['beta']) / np.array(effective_num)
    weights = weights / np.sum(weights) * 7.0
    weights[6] = weights[6] * cfg['w_surprise_mult']
    cb_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=cb_weights, label_smoothing=cfg['label_smoothing'])
    print(f"Pesos de pérdida calculados: {cb_weights.cpu().numpy().round(4).tolist()}")

    # 4. Construcción del modelo y carga de inicialización Etapa A
    model = HybridFERModelV2(num_classes=7, dropout_p=cfg['dropout']).to(device)
    init_stage_a = Path('models/temp_hibrido_v2.pth')
    if init_stage_a.exists():
        print(f"Cargando inicialización Etapa A estándar: {init_stage_a}")
        state = torch.load(init_stage_a, weights_only=True, map_location=device)
        model.load_state_dict(state)
    else:
        print("AVISO: No se encontró temp_hibrido_v2.pth, entrenando con pesos preentrenados ImageNet.")

    # Descongelar backbone para Fine-Tuning completo (Etapa B)
    for param in model.features.parameters():
        param.requires_grad = True

    # 5. Optimizador con discriminative LR y Scheduler
    optimizer = torch.optim.AdamW([
        {'params': model.features.parameters(), 'lr': cfg['lr_backbone']},
        {'params': model.pos_embedding, 'lr': cfg['lr_head']},
        {'params': model.transformer.parameters(), 'lr': cfg['lr_head']},
        {'params': model.classifier.parameters(), 'lr': cfg['lr_head']}
    ], weight_decay=cfg['weight_decay'])

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, min_lr=1e-6)

    out_models_dir = Path('models/final')
    out_models_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_models_dir / 'best_model_trial21_seed42.pth'

    best_val_f1 = -1.0
    best_epoch = -1
    best_val_metrics = {}
    epochs_no_improve = 0

    print(f"\nIniciando Etapa B (Fine-Tuning completo) por hasta {cfg['max_epochs']} épocas (paciencia {cfg['patience']})...")
    for epoch in range(1, cfg['max_epochs'] + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y)

        train_loss = running_loss / len(train_loader.dataset)

        # Validación
        y_val_true, y_val_pred, probs_val = evaluate_model_on_loader(model, val_loader, device)
        val_m = compute_metrics(y_val_true, y_val_pred, probs_val)
        val_acc = val_m['accuracy']
        val_f1 = val_m['f1_macro']
        scheduler.step(val_acc)

        ep_time = time.time() - t0
        print(f"Época {epoch:02d}/{cfg['max_epochs']:02d} [{ep_time:.1f}s] - Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1-Mac: {val_f1:.4f} | Disgust F1: {val_m['per_class']['Disgust']['f1']:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_val_metrics = val_m
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"  --> [NUEVO MEJOR] Checkpoint guardado en {best_ckpt_path} (Val F1-Macro: {val_f1:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg['patience']:
                print(f"  --> Early stopping ejecutado en época {epoch} (sin mejora por {cfg['patience']} épocas consecutivas).")
                break

    print(f"\nEntrenamiento finalizado. Mejor época: {best_epoch} con Val F1-Macro: {best_val_f1:.4f}")

    # 6. Evaluación única e imparcial en Test-RAF y Test-FER
    print(f"\nCargando mejor modelo desde {best_ckpt_path} para evaluación de prueba...")
    model.load_state_dict(torch.load(best_ckpt_path, weights_only=True, map_location=device))

    raf_test_ds = ImageFolder(root='data/RAF-DB/DATASET/test', transform=get_eval_transforms())
    fer_test_ds = ImageFolder(root='data/FER-2013/test', transform=get_eval_transforms())
    raf_test_loader = DataLoader(raf_test_ds, batch_size=64, shuffle=False, num_workers=2)
    fer_test_loader = DataLoader(fer_test_ds, batch_size=64, shuffle=False, num_workers=2)

    y_raf_true, y_raf_pred, probs_raf = evaluate_model_on_loader(model, raf_test_loader, device)
    m_raf = compute_metrics(y_raf_true, y_raf_pred, probs_raf)

    y_fer_true, y_fer_pred, probs_fer = evaluate_model_on_loader(model, fer_test_loader, device)
    m_fer = compute_metrics(y_fer_true, y_fer_pred, probs_fer)

    print(f"Resultados Finales en RAF-DB Test: Acc: {m_raf['accuracy']*100:.2f}% | F1-Mac: {m_raf['f1_macro']:.4f} | Disgust F1: {m_raf['per_class']['Disgust']['f1']:.4f}")
    print(f"Resultados Finales en FER-2013 Test: Acc: {m_fer['accuracy']*100:.2f}% | F1-Mac: {m_fer['f1_macro']:.4f} | Disgust F1: {m_fer['per_class']['Disgust']['f1']:.4f}")

    out_results_dir = Path('results/final')
    out_results_dir.mkdir(parents=True, exist_ok=True)
    summary_data = {
        'model_name': 'Trial 21 (Final Seed 42)',
        'best_epoch': best_epoch,
        'hyperparameters': cfg,
        'val_metrics': best_val_metrics,
        'test_raf_metrics': m_raf,
        'test_fer_metrics': m_fer
    }
    with open(out_results_dir / 'final_model_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=2)

    np.savez_compressed(out_results_dir / 'final_model_preds_raf.npz', y_true=y_raf_true, y_pred=y_raf_pred, probs=probs_raf)
    np.savez_compressed(out_results_dir / 'final_model_preds_fer.npz', y_true=y_fer_true, y_pred=y_fer_pred, probs=probs_fer)
    print(f"Métricas y predicciones guardadas en: {out_results_dir}")

    # 7. Exportación a ONNX y verificación de paridad estricta
    onnx_path = out_models_dir / 'best_model_trial21_seed42.onnx'
    print(f"\nExportando modelo a ONNX en {onnx_path}...")
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224, device=device)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
        opset_version=14
    )
    print("Exportación a ONNX completada.")

    # Verificación de paridad numérica
    import onnxruntime as ort
    ort_session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    dummy_np = dummy_input.cpu().numpy()
    with torch.no_grad():
        pt_out = model(dummy_input).cpu().numpy()
    ort_out = ort_session.run(None, {'input': dummy_np})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"Paridad numérica PyTorch vs ONNX Runtime CPU: Max Diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"Fallo en paridad numérica: {max_diff} >= 1e-4"
    print("-> PARIDAD NUMÉRICA ESTRICTA VERIFICADA (< 1e-4) EXITOSAMENTE.")

    # 8. Benchmark de Latencia Edge en CPU (ONNX Runtime, batch=1)
    print("\nEjecutando benchmark de latencia ONNX Runtime CPU (batch=1)...")
    latencies = []
    # Warmup
    for _ in range(25):
        _ = ort_session.run(None, {'input': dummy_np})
    # Mediciones
    for _ in range(250):
        t_start = time.perf_counter()
        _ = ort_session.run(None, {'input': dummy_np})
        latencies.append((time.perf_counter() - t_start) * 1000.0)

    med_lat = float(np.median(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    mean_lat = float(np.mean(latencies))
    std_lat = float(np.std(latencies))
    print(f"Latencia ONNX CPU (batch=1): Mediana = {med_lat:.2f} ms | P95 = {p95_lat:.2f} ms | Media = {mean_lat:.2f} ± {std_lat:.2f} ms")

    with open(out_results_dir / 'edge_latency_benchmark.json', 'w', encoding='utf-8') as f:
        json.dump({
            'device': 'CPU (ONNX Runtime)',
            'batch_size': 1,
            'warmup_runs': 25,
            'benchmark_runs': 250,
            'median_ms': med_lat,
            'p95_ms': p95_lat,
            'mean_ms': mean_lat,
            'std_ms': std_lat,
            'max_diff_pytorch_onnx': max_diff
        }, f, indent=2)

if __name__ == '__main__':
    main()
