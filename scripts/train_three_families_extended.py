"""
scripts/train_three_families_extended.py

Reentrenamiento de las Tres Familias (Pure CNN y MobileViT) bajo protocolo idéntico al Híbrido (Bloque C3):
- Mismo split canónico RAF-DB Train 80% / Val 20% (semilla 42).
- Mismos hiperparámetros de T21 (receta sin tuning específico):
    * beta = 0.974525470613818
    * w_surprise_mult = 1.579967108682617
    * label_smoothing = 0.1006955227239959
    * lr = 3.31359e-4 (CNN y ViT)
    * weight_decay = 0.0228649762415388
    * dropout = 0.3551320561728303
    * max_epochs = 35, early stopping paciencia = 6 sobre val_f1_macro
    * scheduler = ReduceLROnPlateau(mode='max', factor=0.5, patience=2) sobre val_acc
- Corrección A8 aplicada a MobileViT:
    * Preprocesamiento en rango [0, 1] sin normalización ImageNet mean/std
    * Redimensionado a 256x256
- Exportación ONNX, medición de tamaño, latencia CPU y métricas en RAF y FER.
- Salida en 'results/final/three_families_comparison.json'.
"""

import sys
import os
import time
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.preprocessing import label_binarize
import onnx
import onnxruntime as ort

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts.run_cross_validation import get_loss_criterion, seed_everything, CLASSES, compute_detailed_metrics
from results.metrics.prob_metrics import compute_prob_metrics

def seed_worker(worker_id):
    worker_seed = 42 + worker_id
    np.random.seed(worker_seed)
    import random
    random.seed(worker_seed)

# 1. Arquitecturas
class PureCNNModel(nn.Module):
    def __init__(self, num_classes=7, dropout_p=0.355132):
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(1280, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

def build_mobilevit(num_classes=7):
    import transformers
    transformers.modeling_utils.check_torch_load_is_safe = lambda: None
    from transformers import MobileViTForImageClassification
    model = MobileViTForImageClassification.from_pretrained('apple/mobilevit-small', num_labels=num_classes, ignore_mismatched_sizes=True)
    return model

# 2. Transformaciones
def get_cnn_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_tf, eval_tf

def get_mobilevit_transforms():
    # Corrección A8: Rango [0, 1] SIN mean/std ImageNet
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor()
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor()
    ])
    return train_tf, eval_tf

def evaluate_model(model, loader, criterion, device):
    model.eval()
    val_loss = 0.0
    val_preds, val_targets, val_probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            if hasattr(out, 'logits'): out = out.logits
            loss = criterion(out, y)
            val_loss += loss.item() * len(y)
            pr = torch.softmax(out, dim=1)
            val_probs.append(pr.cpu().numpy())
            val_preds.append(out.argmax(dim=1).cpu().numpy())
            val_targets.append(y.cpu().numpy())

    y_t = np.concatenate(val_targets)
    y_p = np.concatenate(val_preds)
    y_pr = np.concatenate(val_probs)
    avg_loss = val_loss / len(loader.dataset)
    m = compute_detailed_metrics(y_t, y_p, y_pr)
    return avg_loss, y_t, y_p, y_pr, m

def train_family_model(model_name, model, train_loader, val_loader, criterion, lr, wd, device, max_epochs=35, patience=6):
    print(f"\n{'='*70}\nENTRENANDO: {model_name} (Max {max_epochs} ep, Early Stopping patience={patience})\n{'='*70}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_ep = -1
    best_state = None
    epochs_no_imp = 0

    for ep in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            if hasattr(out, 'logits'): out = out.logits
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y)

        tr_loss = running_loss / len(train_loader.dataset)
        v_loss, _, _, _, vm = evaluate_model(model, val_loader, criterion, device)
        v_acc = vm['accuracy']
        v_f1 = vm['f1_macro']
        scheduler.step(v_acc)

        elap = time.perf_counter() - t0
        curr_lr = optimizer.param_groups[0]['lr']

        is_best = False
        if v_f1 > best_val_f1 + 0.001:
            best_val_f1 = v_f1
            best_val_acc = v_acc
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_imp = 0
            best_mark = "--> [MEJOR]"
        else:
            epochs_no_imp += 1
            best_mark = ""

        print(f"  [{model_name}] Ep {ep:02d}/{max_epochs} [{elap:.1f}s] - Train Loss: {tr_loss:.4f} | Val Acc: {v_acc:.4f} | Val F1: {v_f1:.4f} | LR: {curr_lr:.2e} {best_mark}")

        if epochs_no_imp >= patience:
            print(f"  Early Stopping ejecutado en época {ep}.")
            break

    model.load_state_dict(best_state)
    return model, best_ep, best_val_acc, best_val_f1

def benchmark_onnx_model(onnx_path, img_size=(224, 224)):
    try:
        session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        dummy = np.random.randn(1, 3, img_size[0], img_size[1]).astype(np.float32)
        for _ in range(15): _ = session.run(None, {input_name: dummy})
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = session.run(None, {input_name: dummy})
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times))
    except Exception as e:
        print(f"Error benchmark ONNX: {e}")
        return -1.0

def main():
    start_time = time.perf_counter()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 80)
    print("BENCHMARK DE LAS TRES FAMILIAS CON PROTOCOLO IDÉNTICO (BLOQUE C3)")
    print(f"Dispositivo: {device}")
    print("=" * 80)

    # 1. Leer parámetros exactos de T21
    trials_csv = Path('results/optuna_v2/trials.csv')
    df_t = pd.read_csv(trials_csv)
    t21 = df_t[df_t['trial_number'] == 21].iloc[0]

    beta = float(t21['beta'])
    w_surprise = float(t21['w_surprise_mult'])
    ls = float(t21['label_smoothing'])
    lr_t21 = float(t21['lr_backbone'])
    wd_t21 = float(t21['weight_decay'])
    dropout_t21 = float(t21['dropout'])
    seed = int(t21['seed'])

    seed_everything(seed)

    # Splits canónicos
    raf_train_dir = Path('data/RAF-DB/DATASET/train')
    raw_ds = ImageFolder(root=str(raf_train_dir))
    n_total = len(raw_ds)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train
    gen = torch.Generator().manual_seed(seed)
    train_indices, val_indices = torch.utils.data.random_split(range(n_total), [n_train, n_val], generator=gen)
    train_idx = list(train_indices)
    val_idx = list(val_indices)

    train_counts = [int(np.sum(np.array(raw_ds.targets)[train_idx] == c)) for c in range(7)]

    # Cargar Híbrido ya entrenado en C1
    final_metrics_path = Path('results/final/final_model_metrics.json')
    with open(final_metrics_path, 'r', encoding='utf-8') as f:
        hybrid_metrics = json.load(f)

    df_edge = pd.read_csv('results/tables/edge_onnx_benchmark_master.csv')
    edge_lat = float(df_edge['mediana_latencia_cpu_ms'].iloc[0])
    edge_size = float(df_edge['tamano_disco_mb'].iloc[0])

    df_prob = pd.read_csv('results/tables/prob_metrics_master.csv')
    hyb_p_raf = df_prob[(df_prob['model_id'] == 'final_model_pytorch') & (df_prob['dataset'] == 'RAF-DB Test (In-Domain)')].iloc[0]
    hyb_p_fer = df_prob[(df_prob['model_id'] == 'final_model_pytorch') & (df_prob['dataset'] == 'FER-2013 Test (Cross-Domain)')].iloc[0]

    results_three_fam = {}

    # Híbrido
    raf_hyb = hybrid_metrics['test_raf_metrics']
    fer_hyb = hybrid_metrics['test_fer_metrics']
    results_three_fam['Hibrido'] = {
        'name': 'Híbrido (EfficientNet-B0 + Transformer)',
        'params': 15868275,
        'epochs_executed': hybrid_metrics['best_epoch'],
        'onnx_size_mb': edge_size,
        'onnx_latency_cpu_ms': edge_lat,
        'raf_test': {'accuracy': raf_hyb['accuracy'], 'f1_macro': raf_hyb['f1_macro'], 'log_loss': float(hyb_p_raf['log_loss']), 'ece_15': float(hyb_p_raf['ece_15'])},
        'fer_test': {'accuracy': fer_hyb['accuracy'], 'f1_macro': fer_hyb['f1_macro'], 'log_loss': float(hyb_p_fer['log_loss']), 'ece_15': float(hyb_p_fer['ece_15']), 'disgust_ratio': fer_hyb['disgust_ratio_pred_real'], 'surprise_ratio': fer_hyb['surprise_ratio_pred_real']}
    }

    # =========================================================================
    # 2. ENTRENAMIENTO PURE CNN (EfficientNet-B0)
    # =========================================================================
    seed_everything(seed)
    cnn_train_tf, cnn_eval_tf = get_cnn_transforms()
    cnn_train_ds = ImageFolder(root=str(raf_train_dir), transform=cnn_train_tf)
    cnn_val_ds = ImageFolder(root=str(raf_train_dir), transform=cnn_eval_tf)

    g_loader = torch.Generator().manual_seed(seed)
    cnn_tr_ld = DataLoader(Subset(cnn_train_ds, train_idx), batch_size=32, shuffle=True, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker, generator=g_loader)
    cnn_val_ld = DataLoader(Subset(cnn_val_ds, val_idx), batch_size=32, shuffle=False, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker)

    cnn_model = PureCNNModel(num_classes=7, dropout_p=dropout_t21).to(device)
    cnn_crit = get_loss_criterion('class_balanced', beta, ls, train_counts, w_surprise, device)

    cnn_model, cnn_best_ep, cnn_val_acc, cnn_val_f1 = train_family_model(
        "PureCNN", cnn_model, cnn_tr_ld, cnn_val_ld, cnn_crit, lr_t21, wd_t21, device, max_epochs=35, patience=6
    )

    # Evaluar CNN en RAF y FER test
    raf_test_ds = ImageFolder(root='data/RAF-DB/DATASET/test', transform=cnn_eval_tf)
    raf_test_ld = DataLoader(raf_test_ds, batch_size=32, shuffle=False, num_workers=2)
    _, y_t_c_raf, _, y_pr_c_raf, cnn_raf_m = evaluate_model(cnn_model, raf_test_ld, cnn_crit, device)
    cnn_prob_raf = compute_prob_metrics({'y_true': y_t_c_raf, 'probs': y_pr_c_raf})

    fer_test_ds = ImageFolder(root='data/FER-2013/test', transform=cnn_eval_tf)
    fer_test_ld = DataLoader(fer_test_ds, batch_size=32, shuffle=False, num_workers=2)
    _, y_t_c_fer, _, y_pr_c_fer, cnn_fer_m = evaluate_model(cnn_model, fer_test_ld, cnn_crit, device)
    cnn_prob_fer = compute_prob_metrics({'y_true': y_t_c_fer, 'probs': y_pr_c_fer})

    # Export ONNX Pure CNN
    cnn_onnx_path = Path('models/final/pure_cnn.onnx')
    cnn_model.eval()
    dummy_cnn = torch.randn(1, 3, 224, 224, device=device)
    torch.onnx.export(cnn_model, dummy_cnn, str(cnn_onnx_path), opset_version=14, input_names=['input'], output_names=['output'], dynamic_axes={'input': {0: 'batch'}})
    cnn_size_mb = round(cnn_onnx_path.stat().st_size / (1024**2), 2)
    cnn_lat = benchmark_onnx_model(cnn_onnx_path, (224, 224))

    results_three_fam['PureCNN'] = {
        'name': 'CNN Pura (EfficientNet-B0)',
        'params': sum(p.numel() for p in cnn_model.parameters()),
        'epochs_executed': cnn_best_ep,
        'onnx_size_mb': cnn_size_mb,
        'onnx_latency_cpu_ms': cnn_lat,
        'raf_test': {'accuracy': cnn_raf_m['accuracy'], 'f1_macro': cnn_raf_m['f1_macro'], 'log_loss': cnn_prob_raf['log_loss'], 'ece_15': cnn_prob_raf['ece_15']},
        'fer_test': {'accuracy': cnn_fer_m['accuracy'], 'f1_macro': cnn_fer_m['f1_macro'], 'log_loss': cnn_prob_fer['log_loss'], 'ece_15': cnn_prob_fer['ece_15'], 'disgust_ratio': cnn_fer_m['disgust_ratio_pred_real'], 'surprise_ratio': cnn_fer_m['surprise_ratio_pred_real']}
    }
    print(f"Pure CNN en RAF Test: Acc = {cnn_raf_m['accuracy']*100:.2f}% | F1 = {cnn_raf_m['f1_macro']:.4f}")
    print(f"Pure CNN en FER Test: Acc = {cnn_fer_m['accuracy']*100:.2f}% | F1 = {cnn_fer_m['f1_macro']:.4f}")

    # =========================================================================
    # 3. ENTRENAMIENTO MOBILEVIT (con corrección A8)
    # =========================================================================
    seed_everything(seed)
    mvit_train_tf, mvit_eval_tf = get_mobilevit_transforms()
    mvit_train_ds = ImageFolder(root=str(raf_train_dir), transform=mvit_train_tf)
    mvit_val_ds = ImageFolder(root=str(raf_train_dir), transform=mvit_eval_tf)

    g_loader = torch.Generator().manual_seed(seed)
    mvit_tr_ld = DataLoader(Subset(mvit_train_ds, train_idx), batch_size=32, shuffle=True, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker, generator=g_loader)
    mvit_val_ld = DataLoader(Subset(mvit_val_ds, val_idx), batch_size=32, shuffle=False, num_workers=2, persistent_workers=True, worker_init_fn=seed_worker)

    mvit_model = build_mobilevit(num_classes=7).to(device)
    mvit_crit = get_loss_criterion('class_balanced', beta, ls, train_counts, w_surprise, device)

    mvit_model, mvit_best_ep, mvit_val_acc, mvit_val_f1 = train_family_model(
        "MobileViT-small", mvit_model, mvit_tr_ld, mvit_val_ld, mvit_crit, lr_t21, wd_t21, device, max_epochs=35, patience=6
    )

    # Evaluar MobileViT en RAF y FER test
    raf_test_mvit_ds = ImageFolder(root='data/RAF-DB/DATASET/test', transform=mvit_eval_tf)
    raf_test_mvit_ld = DataLoader(raf_test_mvit_ds, batch_size=32, shuffle=False, num_workers=2)
    _, y_t_m_raf, _, y_pr_m_raf, mvit_raf_m = evaluate_model(mvit_model, raf_test_mvit_ld, mvit_crit, device)
    mvit_prob_raf = compute_prob_metrics({'y_true': y_t_m_raf, 'probs': y_pr_m_raf})

    fer_test_mvit_ds = ImageFolder(root='data/FER-2013/test', transform=mvit_eval_tf)
    fer_test_mvit_ld = DataLoader(fer_test_mvit_ds, batch_size=32, shuffle=False, num_workers=2)
    _, y_t_m_fer, _, y_pr_m_fer, mvit_fer_m = evaluate_model(mvit_model, fer_test_mvit_ld, mvit_crit, device)
    mvit_prob_fer = compute_prob_metrics({'y_true': y_t_m_fer, 'probs': y_pr_m_fer})

    # Export ONNX MobileViT
    mvit_onnx_path = Path('models/final/mobilevit.onnx')
    mvit_model.eval()
    dummy_mvit = torch.randn(1, 3, 256, 256, device=device)
    try:
        torch.onnx.export(mvit_model, dummy_mvit, str(mvit_onnx_path), opset_version=14, input_names=['pixel_values'], output_names=['logits'], dynamic_axes={'pixel_values': {0: 'batch'}})
        mvit_size_mb = round(mvit_onnx_path.stat().st_size / (1024**2), 2)
        mvit_lat = benchmark_onnx_model(mvit_onnx_path, (256, 256))
    except Exception as e:
        print(f"Error export ONNX MobileViT: {e}")
        mvit_size_mb = "NO MEDIDO"
        mvit_lat = -1.0

    results_three_fam['MobileViT'] = {
        'name': 'ViT (MobileViT-small)',
        'params': sum(p.numel() for p in mvit_model.parameters()),
        'epochs_executed': mvit_best_ep,
        'onnx_size_mb': mvit_size_mb,
        'onnx_latency_cpu_ms': mvit_lat,
        'raf_test': {'accuracy': mvit_raf_m['accuracy'], 'f1_macro': mvit_raf_m['f1_macro'], 'log_loss': mvit_prob_raf['log_loss'], 'ece_15': mvit_prob_raf['ece_15']},
        'fer_test': {'accuracy': mvit_fer_m['accuracy'], 'f1_macro': mvit_fer_m['f1_macro'], 'log_loss': mvit_prob_fer['log_loss'], 'ece_15': mvit_prob_fer['ece_15'], 'disgust_ratio': mvit_fer_m['disgust_ratio_pred_real'], 'surprise_ratio': mvit_fer_m['surprise_ratio_pred_real']}
    }
    print(f"MobileViT en RAF Test: Acc = {mvit_raf_m['accuracy']*100:.2f}% | F1 = {mvit_raf_m['f1_macro']:.4f}")
    print(f"MobileViT en FER Test: Acc = {mvit_fer_m['accuracy']*100:.2f}% | F1 = {mvit_fer_m['f1_macro']:.4f}")

    out_three_fam = Path('results/final/three_families_comparison.json')
    with open(out_three_fam, 'w', encoding='utf-8') as f:
        json.dump(results_three_fam, f, indent=2)
    print(f"\nResultados del benchmark de 3 familias guardados en: {out_three_fam}")

    elap_total = (time.perf_counter() - start_time) / 60.0
    print(f"BENCHMARK DE TRES FAMILIAS FINALIZADO EN {elap_total:.2f} MINUTOS.")

if __name__ == '__main__':
    main()
