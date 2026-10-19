import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from scipy.stats import chi2

os.makedirs('figures/confusion_matrices', exist_ok=True)
os.makedirs('figures/roc_pr', exist_ok=True)
os.makedirs('reports', exist_ok=True)

class_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred, labels=range(7))
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=cm, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('Verdadero')
    plt.xlabel('Predicción')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def plot_roc_pr_curves(y_true, probs, title_prefix, filename_prefix):
    from sklearn.preprocessing import label_binarize
    y_bin = label_binarize(y_true, classes=range(7))
    
    plt.figure(figsize=(12, 5))
    
    # ROC
    plt.subplot(1, 2, 1)
    for i, class_name in enumerate(class_names):
        if np.sum(y_bin[:, i]) > 0:
            fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{class_name} (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('Falsos Positivos')
    plt.ylabel('Verdaderos Positivos')
    plt.title(f'{title_prefix} - Curvas ROC')
    plt.legend(loc="lower right", fontsize=8)
    
    # PR
    plt.subplot(1, 2, 2)
    for i, class_name in enumerate(class_names):
        if np.sum(y_bin[:, i]) > 0:
            p, r, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
            from sklearn.metrics import average_precision_score
            ap = average_precision_score(y_bin[:, i], probs[:, i])
            plt.plot(r, p, label=f'{class_name} (AP = {ap:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'{title_prefix} - Curvas PR')
    plt.legend(loc="lower left", fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f'{filename_prefix}_roc_pr.png', dpi=300)
    plt.close()

def bootstrap_ci(y_true, y_pred, n_bootstraps=1000, ci=95):
    from sklearn.metrics import accuracy_score
    np.random.seed(42)
    scores = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        indices = np.random.randint(0, n, n)
        scores.append(accuracy_score(y_true[indices], y_pred[indices]))
    lower = np.percentile(scores, (100 - ci) / 2)
    upper = np.percentile(scores, 100 - (100 - ci) / 2)
    return np.mean(scores), lower, upper

def mcnemar_test(y_true, y_pred1, y_pred2):
    c00 = np.sum((y_pred1 == y_true) & (y_pred2 == y_true))
    c01 = np.sum((y_pred1 == y_true) & (y_pred2 != y_true))
    c10 = np.sum((y_pred1 != y_true) & (y_pred2 == y_true))
    c11 = np.sum((y_pred1 != y_true) & (y_pred2 != y_true))
    
    statistic = ((np.abs(c01 - c10) - 1)**2) / (c01 + c10 + 1e-10)
    p_value = 1 - chi2.cdf(statistic, 1)
    return statistic, p_value

# Load data
models = ['V1', 'V2', 'Optuna2']
splits = ['Train', 'Val', 'Test-RAF', 'Test-FER']

report_lines = ["# Reporte de Fase 1: Evaluación Extendida\n"]

# 1.4 y 1.3
for model in models:
    for split in splits:
        npz_path = f'results/preds/{model}_{split}.npz'
        if not os.path.exists(npz_path): continue
        data = np.load(npz_path)
        y_true, y_pred, probs = data['y_true'], data['y_pred'], data['probs']
        
        plot_confusion_matrix(y_true, y_pred, f"Matriz Confusión - {model} ({split})", f"figures/confusion_matrices/{model}_{split}_cm.png")
        if split in ['Test-RAF', 'Test-FER']:
            plot_roc_pr_curves(y_true, probs, f"{model} ({split})", f"figures/roc_pr/{model}_{split}")

# 1.5 Brechas de Generalización
report_lines.append("## 1.5 Brechas de Sobreajuste (Accuracy)\n")
for model in models:
    try:
        with open(f'results/metrics/{model}_Train.json') as f: train_acc = json.load(f)['accuracy']
        with open(f'results/metrics/{model}_Test-RAF.json') as f: test_acc = json.load(f)['accuracy']
        with open(f'results/metrics/{model}_Test-FER.json') as f: ood_acc = json.load(f)['accuracy']
        report_lines.append(f"- **{model}**: In-Domain Gap = {train_acc - test_acc:.4f} | OOD Gap = {train_acc - ood_acc:.4f}")
    except:
        pass
report_lines.append("\n")

# 1.6 Bootstrap y McNemar
report_lines.append("## 1.6 Intervalos Bootstrap (95%) y Test de McNemar\n")
try:
    y_true = np.load(f'results/preds/V2_Test-RAF.npz')['y_true']
    pred_v1 = np.load(f'results/preds/V1_Test-RAF.npz')['y_pred']
    pred_v2 = np.load(f'results/preds/V2_Test-RAF.npz')['y_pred']
    pred_op = np.load(f'results/preds/Optuna2_Test-RAF.npz')['y_pred']
    
    report_lines.append("### Intervalos de Confianza (Test-RAF)")
    m, l, u = bootstrap_ci(y_true, pred_v1)
    report_lines.append(f"- **V1**: {m:.4f} [{l:.4f}, {u:.4f}]")
    m, l, u = bootstrap_ci(y_true, pred_v2)
    report_lines.append(f"- **V2 Campeón**: {m:.4f} [{l:.4f}, {u:.4f}]")
    m, l, u = bootstrap_ci(y_true, pred_op)
    report_lines.append(f"- **Optuna 2**: {m:.4f} [{l:.4f}, {u:.4f}]\n")
    
    report_lines.append("### Test de McNemar (Test-RAF)")
    stat, p = mcnemar_test(y_true, pred_v1, pred_v2)
    report_lines.append(f"- **V1 vs V2 Campeón**: estadístico={stat:.2f}, p-valor={p:.4e}")
    stat, p = mcnemar_test(y_true, pred_v2, pred_op)
    report_lines.append(f"- **V2 Campeón vs Optuna 2**: estadístico={stat:.2f}, p-valor={p:.4e}")
except Exception as e:
    report_lines.append(f"Error procesando McNemar: {e}")

with open('reports/fase1_metrics_report.md', 'w', encoding='utf-8') as f:
    f.writelines(line + '\n' for line in report_lines)
    
print("Fase 1 report generation complete.")
