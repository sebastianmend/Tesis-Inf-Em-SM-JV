import os
import json
import time
import torch
import torchvision
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    matthews_corrcoef, cohen_kappa_score, log_loss, roc_auc_score,
    average_precision_score, confusion_matrix
)
from sklearn.preprocessing import label_binarize
from scipy.stats import chi2, binomtest
import onnxruntime as ort

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
    print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")

import sys
sys.path.insert(0, os.path.abspath('.'))

class HybridFERModelV1(torch.nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.cnn = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = self.cnn.features
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=1280, nhead=8, batch_first=True)
        self.transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.classifier = torch.nn.Sequential(torch.nn.Dropout(p=0.2), torch.nn.Linear(1280, num_classes))
        
    def forward(self, x):
        x = self.features(x)
        B, C, H, W = x.shape
        x = x.view(B, C, H*W).permute(0, 2, 1)
        x = self.transformer(x)
        x = x.mean(dim=1) 
        return self.classifier(x)

class HybridFERModelV2(torch.nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1).features
        for param in self.features.parameters():
            param.requires_grad = False
        self.pos_embedding = torch.nn.Parameter(torch.zeros(1, 49, 1280))
        torch.nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=1280, nhead=8, batch_first=True, activation='gelu')
        self.transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(p=0.3),
            torch.nn.Linear(1280, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        B, C, H, W = x.shape
        x = x.view(B, C, H*W).permute(0, 2, 1)
        x = x + self.pos_embedding
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)

# -------------------------------------------------------------
# 1. LATENCY MEASUREMENTS
# -------------------------------------------------------------
def measure_latency():
    print("\n=== 1. LATENCY MEASUREMENT ===")
    models = {
        'V1': ('models/best_hybrid_model.pth', HybridFERModelV1),
        'V2': ('models/best_ft_hibrido_v2.pth', HybridFERModelV2),
        'Optuna2': ('models/best_ft_hibrido_v2_optuna.pth', HybridFERModelV2)
    }
    
    latency_results = {}
    
    # Synthetic batch 1 on GPU
    dummy_input = torch.randn(1, 3, 224, 224, device=device)
    
    for mname, (mpath, mclass) in models.items():
        model = mclass().to(device)
        state_dict = torch.load(mpath, map_location=device, weights_only=False)
        model.load_state_dict(state_dict)
        model.eval()
        
        # Warmup >= 20
        with torch.no_grad():
            for _ in range(25):
                _ = model(dummy_input)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
        
        # Measurement >= 200
        runs = 250
        times = []
        with torch.no_grad():
            for _ in range(runs):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(dummy_input)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000.0) # ms
                
        times = np.array(times)
        latency_results[mname] = {
            'median_ms': float(np.median(times)),
            'p95_ms': float(np.percentile(times, 95)),
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'runs': runs,
            'warmup': 25
        }
        print(f"GPU Batch 1 - {mname}: Median = {latency_results[mname]['median_ms']:.2f} ms, p95 = {latency_results[mname]['p95_ms']:.2f} ms")

    # ONNX Runtime CPU Batch 1
    onnx_path = 'models/best_ft_hibrido_v2.onnx'
    if os.path.exists(onnx_path):
        session_cpu = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        input_name = session_cpu.get_inputs()[0].name
        dummy_np = np.random.randn(1, 3, 224, 224).astype(np.float32)
        
        # Warmup >= 20
        for _ in range(25):
            _ = session_cpu.run(None, {input_name: dummy_np})
            
        runs = 250
        times_onnx = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = session_cpu.run(None, {input_name: dummy_np})
            t1 = time.perf_counter()
            times_onnx.append((t1 - t0) * 1000.0)
            
        times_onnx = np.array(times_onnx)
        latency_results['ONNX_CPU_V2'] = {
            'median_ms': float(np.median(times_onnx)),
            'p95_ms': float(np.percentile(times_onnx, 95)),
            'mean_ms': float(np.mean(times_onnx)),
            'std_ms': float(np.std(times_onnx)),
            'runs': runs,
            'warmup': 25
        }
        print(f"ONNX CPU Batch 1 - V2: Median = {latency_results['ONNX_CPU_V2']['median_ms']:.2f} ms, p95 = {latency_results['ONNX_CPU_V2']['p95_ms']:.2f} ms")

    return latency_results

# -------------------------------------------------------------
# 2. MCNEMAR TESTS
# -------------------------------------------------------------
def compute_mcnemar():
    print("\n=== 2. MCNEMAR TESTS ===")
    partitions = ['Test-RAF', 'Test-FER']
    pairs = [
        ('V1', 'V2'),
        ('V2', 'Optuna2'),
        ('V1', 'Optuna2')
    ]
    
    mcnemar_results = {}
    
    for part in partitions:
        mcnemar_results[part] = {}
        # Load predictions
        preds = {}
        y_trues = {}
        for mname in ['V1', 'V2', 'Optuna2']:
            data = np.load(f'results/preds/{mname}_{part}.npz')
            preds[mname] = data['y_pred']
            y_trues[mname] = data['y_true']
            
        y_true = y_trues['V1']
        
        for m1, m2 in pairs:
            corr1 = (preds[m1] == y_true)
            corr2 = (preds[m2] == y_true)
            
            # Contingency table
            a = int(np.sum(corr1 & corr2))
            b = int(np.sum(corr1 & (~corr2))) # M1 correct, M2 incorrect
            c = int(np.sum((~corr1) & corr2)) # M1 incorrect, M2 correct
            d = int(np.sum((~corr1) & (~corr2)))
            
            # With Edwards continuity correction
            stat_corr = ((abs(b - c) - 1.0) ** 2) / (b + c) if (b + c) > 0 else 0.0
            p_corr = float(chi2.sf(stat_corr, df=1))
            
            # Without continuity correction
            stat_asymp = ((b - c) ** 2) / (b + c) if (b + c) > 0 else 0.0
            p_asymp = float(chi2.sf(stat_asymp, df=1))
            
            # Exact Binomial test
            res_binom = binomtest(b, b + c, p=0.5, alternative='two-sided') if (b + c) > 0 else None
            p_exact = float(res_binom.pvalue) if res_binom else 1.0
            
            mcnemar_results[part][f"{m1}_vs_{m2}"] = {
                'a_both_correct': a,
                'b_m1_only': b,
                'c_m2_only': c,
                'd_both_wrong': d,
                'discordant_b_plus_c': b + c,
                'stat_continuity_corrected': float(stat_corr),
                'p_continuity_corrected': p_corr,
                'stat_asymptotic': float(stat_asymp),
                'p_asymptotic': p_asymp,
                'p_exact_binomial': p_exact
            }
            print(f"[{part}] {m1} vs {m2}: b={b}, c={c} | Chi2_corr={stat_corr:.4f}, p_corr={p_corr:.4e} | p_exact={p_exact:.4e}")
            
    return mcnemar_results

# -------------------------------------------------------------
# 3. BOOTSTRAP (1000 resamples, seed 42)
# -------------------------------------------------------------
def compute_bootstrap(n_bootstraps=1000, seed=42):
    print(f"\n=== 3. BOOTSTRAP ({n_bootstraps} resamples, seed {seed}) ===")
    rng = np.random.RandomState(seed)
    partitions = ['Test-RAF', 'Test-FER']
    models = ['V1', 'V2', 'Optuna2']
    
    bootstrap_results = {}
    
    for part in partitions:
        bootstrap_results[part] = {}
        for mname in models:
            data = np.load(f'results/preds/{mname}_{part}.npz')
            y_true = data['y_true']
            y_pred = data['y_pred']
            probs = data['probs']
            n_samples = len(y_true)
            labels_bin = label_binarize(y_true, classes=range(7))
            
            # Point estimates
            pe_acc = float(accuracy_score(y_true, y_pred))
            _, _, pe_f1_mac, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
            pe_f1_mac = float(pe_f1_mac)
            pe_auc_mac = float(roc_auc_score(labels_bin, probs, average='macro', multi_class='ovr'))
            
            boot_acc, boot_f1, boot_auc = [], [], []
            
            # Stratified bootstrap: resample with replacement within each class
            class_indices = [np.where(y_true == c)[0] for c in range(7)]
            for _ in range(n_bootstraps):
                indices = np.concatenate([
                    rng.choice(c_idx, size=len(c_idx), replace=True)
                    for c_idx in class_indices
                ])
                b_y_true = y_true[indices]
                b_y_pred = y_pred[indices]
                b_probs = probs[indices]
                b_labels_bin = label_binarize(b_y_true, classes=range(7))
                
                acc = accuracy_score(b_y_true, b_y_pred)
                _, _, f1_mac, _ = precision_recall_fscore_support(b_y_true, b_y_pred, average='macro', zero_division=0)
                auc_mac = roc_auc_score(b_labels_bin, b_probs, average='macro', multi_class='ovr')
                
                boot_acc.append(acc)
                boot_f1.append(f1_mac)
                boot_auc.append(auc_mac)
                
            boot_acc = np.array(boot_acc)
            boot_f1 = np.array(boot_f1)
            boot_auc = np.array(boot_auc)
            
            bootstrap_results[part][mname] = {
                'accuracy': {
                    'point_estimate': pe_acc,
                    'boot_mean': float(np.mean(boot_acc)),
                    'ci_lower': float(np.percentile(boot_acc, 2.5)),
                    'ci_upper': float(np.percentile(boot_acc, 97.5))
                },
                'f1_macro': {
                    'point_estimate': pe_f1_mac,
                    'boot_mean': float(np.mean(boot_f1)),
                    'ci_lower': float(np.percentile(boot_f1, 2.5)),
                    'ci_upper': float(np.percentile(boot_f1, 97.5))
                },
                'roc_auc_macro': {
                    'point_estimate': pe_auc_mac,
                    'boot_mean': float(np.mean(boot_auc)),
                    'ci_lower': float(np.percentile(boot_auc, 2.5)),
                    'ci_upper': float(np.percentile(boot_auc, 97.5))
                }
            }
            print(f"[{part}] {mname}: Acc={pe_acc:.4f} (CI: [{bootstrap_results[part][mname]['accuracy']['ci_lower']:.4f}, {bootstrap_results[part][mname]['accuracy']['ci_upper']:.4f}]), "
                  f"F1={pe_f1_mac:.4f} (CI: [{bootstrap_results[part][mname]['f1_macro']['ci_lower']:.4f}, {bootstrap_results[part][mname]['f1_macro']['ci_upper']:.4f}]), "
                  f"AUC={pe_auc_mac:.4f} (CI: [{bootstrap_results[part][mname]['roc_auc_macro']['ci_lower']:.4f}, {bootstrap_results[part][mname]['roc_auc_macro']['ci_upper']:.4f}])")
            
    return bootstrap_results

# -------------------------------------------------------------
# 4. GENERALIZATION AND DOMAIN GAPS
# -------------------------------------------------------------
def compute_gaps():
    print("\n=== 4. GENERALIZATION AND DOMAIN GAPS ===")
    models = ['V1', 'V2', 'Optuna2']
    metrics_files = {}
    for m in models:
        metrics_files[m] = {}
        for part in ['Train', 'Val', 'Test-RAF', 'Test-FER']:
            with open(f'results/metrics/{m}_{part}.json') as f:
                metrics_files[m][part] = json.load(f)
                
    gaps = {}
    for m in models:
        gaps[m] = {}
        tr = metrics_files[m]['Train']
        val = metrics_files[m]['Val']
        raf = metrics_files[m]['Test-RAF']
        fer = metrics_files[m]['Test-FER']
        
        # Overfitting gap Val: Train - Val
        # Overfitting gap Test-RAF: Train - Test-RAF
        # Domain gap: Train - Test-FER (Note: combines overfitting + domain shift)
        # Real domain shift gap: Test-RAF - Test-FER
        gaps[m]['overfitting_val'] = {
            'accuracy': tr['accuracy'] - val['accuracy'],
            'f1_macro': tr['f1']['macro'] - val['f1']['macro'],
            'roc_auc_macro': tr['roc_auc_ovr']['macro'] - val['roc_auc_ovr']['macro'],
            'log_loss': tr['log_loss'] - val['log_loss']
        }
        gaps[m]['overfitting_test_raf'] = {
            'accuracy': tr['accuracy'] - raf['accuracy'],
            'f1_macro': tr['f1']['macro'] - raf['f1']['macro'],
            'roc_auc_macro': tr['roc_auc_ovr']['macro'] - raf['roc_auc_ovr']['macro'],
            'log_loss': tr['log_loss'] - raf['log_loss']
        }
        gaps[m]['brecha_dominio_train_fer'] = {
            'accuracy': tr['accuracy'] - fer['accuracy'],
            'f1_macro': tr['f1']['macro'] - fer['f1']['macro'],
            'roc_auc_macro': tr['roc_auc_ovr']['macro'] - fer['roc_auc_ovr']['macro'],
            'log_loss': tr['log_loss'] - fer['log_loss']
        }
        gaps[m]['pure_domain_shift_raf_fer'] = {
            'accuracy': raf['accuracy'] - fer['accuracy'],
            'f1_macro': raf['f1']['macro'] - fer['f1']['macro'],
            'roc_auc_macro': raf['roc_auc_ovr']['macro'] - fer['roc_auc_ovr']['macro'],
            'log_loss': raf['log_loss'] - fer['log_loss']
        }
        print(f"Model {m}:")
        print(f"  Overfitting Gap (Train - Val): Acc Delta = {gaps[m]['overfitting_val']['accuracy']:.4f}, F1 Delta = {gaps[m]['overfitting_val']['f1_macro']:.4f}, AUC Delta = {gaps[m]['overfitting_val']['roc_auc_macro']:.4f}, LL Delta = {gaps[m]['overfitting_val']['log_loss']:.4f}")
        print(f"  Overfitting Gap (Train - Test-RAF): Acc Delta = {gaps[m]['overfitting_test_raf']['accuracy']:.4f}, F1 Delta = {gaps[m]['overfitting_test_raf']['f1_macro']:.4f}, AUC Delta = {gaps[m]['overfitting_test_raf']['roc_auc_macro']:.4f}, LL Delta = {gaps[m]['overfitting_test_raf']['log_loss']:.4f}")
        print(f"  Brecha Dominio (Train - Test-FER): Acc Delta = {gaps[m]['brecha_dominio_train_fer']['accuracy']:.4f}, F1 Delta = {gaps[m]['brecha_dominio_train_fer']['f1_macro']:.4f}, AUC Delta = {gaps[m]['brecha_dominio_train_fer']['roc_auc_macro']:.4f}, LL Delta = {gaps[m]['brecha_dominio_train_fer']['log_loss']:.4f}")
        
    return gaps

# -------------------------------------------------------------
# 5. CONFUSION MATRIX COUNTS (V2 on Test-FER)
# -------------------------------------------------------------
def compute_cm_v2_fer():
    print("\n=== 5. CONFUSION MATRIX V2 ON TEST-FER ===")
    data = np.load('results/preds/V2_Test-FER.npz')
    cm = confusion_matrix(data['y_true'], data['y_pred'], labels=range(7))
    print("Confusion Matrix Counts (7x7):")
    print(cm)
    return cm.tolist()

if __name__ == '__main__':
    latencies = None
    if os.path.exists('results/fase1_rigorous_results.json'):
        try:
            with open('results/fase1_rigorous_results.json', 'r') as f:
                latencies = json.load(f).get('latencies', None)
        except Exception:
            pass
    if latencies is None:
        latencies = measure_latency()
    mcnemar = compute_mcnemar()
    bootstrap = compute_bootstrap(n_bootstraps=1000, seed=42)
    gaps = compute_gaps()
    cm_v2_fer = compute_cm_v2_fer()
    
    final_output = {
        'latencies': latencies,
        'mcnemar': mcnemar,
        'bootstrap': bootstrap,
        'gaps': gaps,
        'confusion_matrix_v2_test_fer': cm_v2_fer
    }
    
    with open('results/fase1_rigorous_results.json', 'w') as f:
        json.dump(final_output, f, indent=2)
    print("\nResults successfully saved to results/fase1_rigorous_results.json")
