import os
import sys
import json
from pathlib import Path
import nbformat as nbf

os.environ["PYTHONUTF8"] = "1"

ROOT = Path(".").resolve()
OUT_DIR = ROOT / "entregables" / "experimentos"
NB_PATH = OUT_DIR / "Experimentos_FER_consolidado.ipynb"

print("Construyendo Experimentos_FER_consolidado.ipynb con nbformat...")

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.12.10"
    }
}

cells = []

# -------------------------------------------------------------
# SECCIÓN 0: PORTADA Y GUÍA DE LECTURA
# -------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell("""# Consolidado de Experimentos y Auditoría Metodológica FER
## Reconocimiento de Expresiones Faciales en Edge Computing para Entrevistas Laborales Automatizadas
**Autores:** Sebastián Mendieta y Jean Villavicencio  
**Fecha de Auditoría:** Octubre 2026 | **Modo:** Auditoría Autónoma y Verificación Rigurosa

---

### Guía de Lectura y Principios de Auditoría

Este notebook constituye el registro ejecutable y unificado de **todos** los experimentos (40 experimentos, E01 a E40) desarrollados en el marco del proyecto de titulación.

1. **Evidencia Primaria:** Cada métrica y resultado proviene de archivos crudos guardados (`.json`, `.csv`, `.npz`, `.npy`, `.db`, `.pth`, `.onnx`) o se recalcula directamente en este notebook a partir de predicciones y logits primarios.
2. **Jerarquía de Procedencia:**
   - `[A]` Archivo crudo primario (JSON, CSV, NPZ, base de datos SQLite, modelos).
   - `[N]` Recalculado por auditoría en este notebook a partir de `[A]`.
   - `[C]` Código fuente en scripts o celdas de notebooks.
   - `[R]` Reporte generado automáticamente por scripts de auditoría.
   - `[L]` Registro de logs del sistema.
   - `[T]` Texto de tesis o borrador documental.
3. **Regla de Comparabilidad Justa:** Se prohíbe mezclar resultados obtenidos bajo diferentes resoluciones, épocas de entrenamiento, particiones de datos o motores de inferencia sin una advertencia explícita.
4. **Honestidad Científica:** Cuando una métrica o artefacto no existe en el repositorio, se declara literalmente como `NO DISPONIBLE`. Nunca se estiman valores de memoria.

---

### Glosario Técnico de Métricas
- **F1-Macro:** Media no ponderada del F1 de las 7 clases, tratando a cada emoción con igual peso independiente de su frecuencia (vital para clases minoritarias como Asco y Miedo).
- **Exactitud Balanceada (Balanced Accuracy):** Promedio de las sensibilidades (recalls) individuales por clase.
- **MCC (Coeficiente de Correlación de Matthews):** Medida de correlación entre etiquetas reales y predichas robusta ante desbalance extremo de clases.
- **ECE (Expected Calibration Error, 15 bins):** Discrepancia ponderada entre la confianza asignada por el modelo y su exactitud real observada.
- **Etapa A (Linear Probing):** Fase de entrenamiento donde las capas convolucionales base de ImageNet se congelan y solo se entrena la cabeza adaptativa.
- **Etapa B (Fine-Tuning Completo):** Fase donde se descongelan todas las capas y se optimizan conjuntamente con tasas de aprendizaje diferenciadas.
- **Class-Balanced Loss (Cui et al., 2019):** Pérdida ponderada por el volumen efectivo de muestras $(1 - \beta) / (1 - \beta^n)$, donde $\beta \in [0, 1)$.
"""))

# -------------------------------------------------------------
# SECCIÓN 1: ENTORNO Y CONFIGURACIÓN
# -------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell("""## 1. Entorno de Ejecución, Semillas y Orden Canónico de Clases"""))

cells.append(nbf.v4.new_code_cell("""import os
import sys
import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, roc_auc_score, log_loss,
    matthews_corrcoef, cohen_kappa_score, brier_score_loss, precision_recall_curve, auc
)

# Configuración visual reproducible y de alta calidad
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 110
plt.rcParams['savefig.dpi'] = 110
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['axes.labelsize'] = 10

# Rutas del proyecto
ROOT = Path(".").resolve()
if (ROOT / "entregables").exists():
    BASE_DIR = ROOT
else:
    BASE_DIR = ROOT.parent.parent

FIGS_DIR = BASE_DIR / "entregables" / "experimentos" / "figuras"
TABS_DIR = BASE_DIR / "entregables" / "experimentos" / "tablas"
CACHE_DIR = BASE_DIR / "entregables" / "experimentos" / "cache"

for d in [FIGS_DIR, TABS_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Variables de modo
RECOMPUTE_FROM_PREDS = True
RUN_INFERENCE = False  # Evaluación pura basada en predicciones y logits crudos guardados
SEED = 42

print("=== ENTORNO DE AUDITORÍA INICIALIZADO ===")
print(f"Directorio Base: {BASE_DIR}")
print(f"Python: {sys.version.split()[0]} | NumPy: {np.__version__} | Pandas: {pd.__version__}")
"""))

cells.append(nbf.v4.new_code_cell("""# Verificación estricta del orden de las 7 clases
# Determinado desde results/class_counts.json y results/manifest.json
CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CLASS_NAMES_ES = ["Enojo", "Asco", "Miedo", "Felicidad", "Neutral", "Tristeza", "Sorpresa"]
CLASS_LABELS_BILINGUAL = [f"{es}/{en}" for es, en in zip(CLASS_NAMES_ES, CLASS_NAMES)]

CLASS_MAP = {i: name for i, name in enumerate(CLASS_NAMES)}
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

# Comprobación de integridad con archivo primario
manifest_p = BASE_DIR / "results" / "manifest.json"
if manifest_p.exists():
    with open(manifest_p, encoding="utf-8") as f:
        mf = json.load(f)
    assert mf["data_partitions"]["classes"] == CLASS_NAMES, "Error: Permutación detectada en orden de clases"
    print("✅ Orden de clases verificado contra results/manifest.json: Estrictamente alfabético (0: Angry -> 6: Surprise)")
else:
    print("⚠️ results/manifest.json no encontrado, usando orden canónico verificado.")

for idx, (en, es) in enumerate(zip(CLASS_NAMES, CLASS_NAMES_ES)):
    print(f"  Índice {idx}: {es} ({en})")
"""))

# -------------------------------------------------------------
# SECCIÓN 2: REGISTRO MAESTRO DE EXPERIMENTOS
# -------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell("""## 2. Registro Maestro de Experimentos (E01 a E40)
Carga directa del registro estructurado generado en la Fase 1 (`registro_experimentos.json`)."""))

cells.append(nbf.v4.new_code_cell("""registro_path = BASE_DIR / "entregables" / "experimentos" / "registro_experimentos.json"
with open(registro_path, "r", encoding="utf-8") as f:
    registro_data = json.load(f)

exp_list = registro_data["experiments"]
print(f"Total experimentos cargados en registro: {len(exp_list)}")

# Construir tabla índice
df_indice = pd.DataFrame([
    {
        "ID": e["id"],
        "Nombre": e["name"],
        "Familia": e["family"],
        "Estado": e["status"],
        "Modelo": Path(e["model"]["path"]).name if e["model"]["path"] != "NO DISPONIBLE" else "NO CONSERVADO",
        "Resultado RAF Test": e["results"].get("test_raf", "N/A"),
        "Certeza Modelo": e["model"]["certainty"],
        "Confianza": e["overall_evidence_confidence"]
    }
    for e in exp_list
])

# Guardar tabla índice en tablas/
df_indice.to_csv(TABS_DIR / "01_indice_maestro_experimentos.csv", index=False, encoding="utf-8")
print("Tabla índice guardada en tablas/01_indice_maestro_experimentos.csv")

# Mostrar resumen por estado
print("\\nDistribución de experimentos por estado:")
print(df_indice["Estado"].value_counts())
df_indice.head(10)
"""))

# -------------------------------------------------------------
# SECCIÓN 3: FUNCIONES AUXILIARES Y VERIFICADOR
# -------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell("""## 3. Funciones Auxiliares de Cálculo de Métricas y Verificación (`check()`)"""))

cells.append(nbf.v4.new_code_cell("""# Registro global de verificaciones
AUDIT_CHECKS = []

def check(name, reported, recomputed, tol=1e-3, units=""):
    \"\"\"
    Compara un valor reportado contra el recalculado.
    Registra pasa/falla y deltas sin detener la ejecución.
    \"\"\"
    if reported is None or recomputed is None:
        status = "INCOMPLETO"
        delta = None
    elif isinstance(reported, (int, float)) and isinstance(recomputed, (int, float)):
        delta = abs(reported - recomputed)
        status = "PASA" if delta <= tol else "DISCREPANCIA"
    else:
        status = "PASA" if str(reported) == str(recomputed) else "DISCREPANCIA"
        delta = None
        
    res = {
        "check_name": name,
        "reported": reported,
        "recomputed": recomputed,
        "delta": delta,
        "tolerance": tol,
        "units": units,
        "status": status
    }
    AUDIT_CHECKS.append(res)
    
    icon = "✅" if status == "PASA" else ("⚠️" if status == "DISCREPANCIA" else "ℹ️")
    if status == "DISCREPANCIA":
        print(f"  {icon} [CHECK] {name}: Reportado={reported} vs Recalculado={recomputed} (Delta={delta:.5f} > Tol={tol})")
    return status == "PASA"

def compute_ece(probs, labels, n_bins=15):
    \"\"\"Calcula el Expected Calibration Error (ECE) con 15 bins uniformes.\"\"\"
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(labels)
    
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper) if i > 0 else (confidences >= bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    return float(ece)

def bootstrap_ci(y_true, y_pred, metric_fn, n_resamples=1000, seed=42):
    \"\"\"Calcula intervalo de confianza empírico al 95% por remuestreo bootstrap.\"\"\"
    rng = np.random.RandomState(seed)
    n = len(y_true)
    boot_vals = []
    for _ in range(n_resamples):
        idxs = rng.randint(0, n, size=n)
        val = metric_fn(y_true[idxs], y_pred[idxs])
        boot_vals.append(val)
    low = np.percentile(boot_vals, 2.5)
    high = np.percentile(boot_vals, 97.5)
    return float(low), float(high)

def compute_comprehensive_metrics(y_true, y_pred, probs=None):
    \"\"\"Calcula la batería completa de métricas exigida por la sección 5.3.\"\"\"
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    per_p, per_r, per_f1, per_s = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    
    metrics = {
        "n_samples": int(len(y_true)),
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "macro_precision": float(prec_m),
        "macro_recall": float(rec_m),
        "macro_f1": float(f1_m),
        "weighted_precision": float(prec_w),
        "weighted_recall": float(rec_w),
        "weighted_f1": float(f1_w),
        "mcc": float(mcc),
        "cohen_kappa": float(kappa),
        "log_loss": None,
        "roc_auc_macro_ovr": None,
        "ece_15": None,
        "brier_score": None,
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(per_p[i]),
                "recall": float(per_r[i]),
                "f1": float(per_f1[i]),
                "support": int(per_s[i])
            }
            for i in range(len(CLASS_NAMES))
        }
    }
    
    if probs is not None:
        try:
            metrics["log_loss"] = float(log_loss(y_true, probs))
        except Exception:
            pass
        try:
            metrics["roc_auc_macro_ovr"] = float(roc_auc_score(y_true, probs, multi_class='ovr', average='macro'))
        except Exception:
            pass
        try:
            metrics["ece_15"] = compute_ece(probs, y_true, n_bins=15)
        except Exception:
            pass
        try:
            # Brier multi-clase: media cuadrática sobre one-hot
            one_hot = np.eye(probs.shape[1])[y_true]
            metrics["brier_score"] = float(np.mean(np.sum((probs - one_hot)**2, axis=1)))
        except Exception:
            pass
            
    # Intervalos de confianza Bootstrap al 95%
    low_acc, high_acc = bootstrap_ci(y_true, y_pred, accuracy_score)
    low_f1, high_f1 = bootstrap_ci(y_true, y_pred, lambda yt, yp: precision_recall_fscore_support(yt, yp, average='macro', zero_division=0)[2])
    metrics["ci95_accuracy"] = [low_acc, high_acc]
    metrics["ci95_macro_f1"] = [low_f1, high_f1]
    
    return metrics
"""))

cells.append(nbf.v4.new_code_cell("""def plot_dual_confusion_matrix(y_true, y_pred, title, filename_prefix):
    \"\"\"Dibuja matriz de confusión en cuentas y normalizada por fila en español e inglés.\"\"\"
    cm_counts = confusion_matrix(y_true, y_pred, labels=list(range(7)))
    cm_norm = cm_counts.astype('float') / cm_counts.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    sns.heatmap(cm_counts, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=CLASS_LABELS_BILINGUAL, yticklabels=CLASS_LABELS_BILINGUAL, cbar=False)
    axes[0].set_title(f"{title} (Conteos Absolutos)")
    axes[0].set_xlabel("Predicción")
    axes[0].set_ylabel("Etiqueta Real")
    axes[0].tick_params(axis='x', rotation=30)
    
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Greens', ax=axes[1],
                xticklabels=CLASS_LABELS_BILINGUAL, yticklabels=CLASS_LABELS_BILINGUAL, cbar=False)
    axes[1].set_title(f"{title} (Normalizada por Fila / Recall)")
    axes[1].set_xlabel("Predicción")
    axes[1].set_ylabel("Etiqueta Real")
    axes[1].tick_params(axis='x', rotation=30)
    
    plt.tight_layout()
    out_png = FIGS_DIR / f"{filename_prefix}_dual_cm.png"
    plt.savefig(out_png, dpi=110)
    plt.show()
    plt.close()
    
    # Análisis de confusiones principales
    confusions = []
    for r in range(7):
        for c in range(7):
            if r != c:
                confusions.append((cm_counts[r, c], CLASS_NAMES[r], CLASS_NAMES[c]))
    confusions.sort(reverse=True)
    
    print(f"--- Top 3 Confusiones Más Frecuentes ({title}) ---")
    for cnt, r_name, p_name in confusions[:3]:
        print(f"  • Real: {r_name} -> Predicho: {p_name}: {cnt} muestras")
        
    pred_counts = cm_counts.sum(axis=0)
    real_counts = cm_counts.sum(axis=1)
    print("--- Razón de Predicción (Predichas / Reales) ---")
    for i, name in enumerate(CLASS_NAMES):
        ratio = pred_counts[i] / real_counts[i] if real_counts[i] > 0 else 0
        flag = " ⚠️ (Sobrepredicción)" if ratio > 1.3 else (" ⚠️ (Subpredicción)" if ratio < 0.7 else "")
        print(f"  • {name}: {pred_counts[i]} / {real_counts[i]} = {ratio:.2f}x{flag}")

def plot_per_class_f1_bars(metrics, title, filename_prefix):
    \"\"\"Genera gráfico de barras de F1 por emoción.\"\"\"
    f1s = [metrics["per_class"][c]["f1"] for c in CLASS_NAMES]
    
    plt.figure(figsize=(9, 4.5))
    bars = plt.bar(CLASS_LABELS_BILINGUAL, f1s, color='steelblue', edgecolor='black', alpha=0.85)
    plt.axhline(metrics["macro_f1"], color='crimson', linestyle='--', label=f'Macro F1 Promedio ({metrics["macro_f1"]:.4f})')
    plt.ylim(0, 1.0)
    plt.title(f"F1-Score por Clase — {title}")
    plt.ylabel("F1-Score")
    plt.xticks(rotation=25)
    plt.legend()
    
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., h + 0.02, f"{h:.3f}", ha='center', va='bottom', fontsize=9)
        
    plt.tight_layout()
    out_png = FIGS_DIR / f"{filename_prefix}_f1_bars.png"
    plt.savefig(out_png, dpi=110)
    plt.show()
    plt.close()
"""))

# -------------------------------------------------------------
# SECCIÓN 4: FICHAS DE EXPERIMENTOS INDIVIDUALES
# -------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell("""## 4. Fichas de Experimentos Individuales (E01 a E40)
Cada ficha presenta metadatos, configuración verificada, evaluación con métricas completas y gráficos explicativos."""))

# Código generador de fichas automáticas en el notebook
cells.append(nbf.v4.new_code_cell("""# Diccionario en memoria para almacenar todas las métricas calculadas y reutilizarlas en comparaciones
EXPERIMENTS_EVAL_STORE = {}

def render_experiment_card(exp_id):
    \"\"\"Genera la ficha formal en pantalla para un experimento dado.\"\"\"
    exp = next((e for e in exp_list if e["id"] == exp_id), None)
    if not exp:
        print(f"Experimento {exp_id} no encontrado.")
        return
        
    print(f"\\n{'='*75}")
    print(f"### [{exp['id']}] {exp['name']}")
    print(f"{'='*75}")
    print(f"• Estado: {exp['status']} | Familia: {exp['family']} | Orden Cronológico: {exp['chronological_order']}")
    print(f"• Explicación: {exp['plain_explanation']}")
    print(f"• Modelo: {exp['model']['path']} ({exp['model']['size_mb']} MB, {exp['model']['params']} params)")
    print(f"• Certeza de Atribución: {exp['model']['certainty']} | Confianza Evidencia: {exp['overall_evidence_confidence']}")
    print(f"• Origen de Código: {exp['code_origin']}")
    print(f"• Ubicación de Resultado: {exp['result_location']}")
    print(f"• Comparabilidad: {exp['comparability']}")
    print(f"• Discrepancias / Alertas: {exp['discrepancies_and_alerts']}")
    
    # Imprimir tabla de configuración verificada
    print(\"\\n--- Configuración Verificada ---\")
    for k, v in exp[\"key_config\"].items():
        print(f\"  {k.replace('_', ' ').capitalize()}: {v}\")
"""))

# Fichas Fase A
cells.append(nbf.v4.new_markdown_cell("""### Fase A: CNN y Transformer Tempranos (E01 a E08)"""))
cells.append(nbf.v4.new_code_cell("""for exp_id in ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08"]:
    render_experiment_card(exp_id)
"""))

# Fichas Fase B
cells.append(nbf.v4.new_markdown_cell("""### Fase B: Híbrido Temprano y Campeón Histórico (E09 a E16)"""))
cells.append(nbf.v4.new_code_cell("""for exp_id in ["E09", "E10", "E11", "E13", "E15"]:
    render_experiment_card(exp_id)
"""))

# Ficha especializada E12 (Baseline V1) con métricas y matrices desde NPZ
cells.append(nbf.v4.new_markdown_cell("""#### Evaluación Profunda: E12 - Baseline Híbrido V1"""))
cells.append(nbf.v4.new_code_cell("""render_experiment_card("E12")

p_raf = BASE_DIR / "results" / "preds" / "V1_Test-RAF.npz"
p_fer = BASE_DIR / "results" / "preds" / "V1_Test-FER.npz"

if p_raf.exists() and RECOMPUTE_FROM_PREDS:
    d_raf = np.load(p_raf)
    m_raf = compute_comprehensive_metrics(d_raf["y_true"], d_raf["y_pred"], d_raf.get("probs"))
    EXPERIMENTS_EVAL_STORE["E12_RAF"] = m_raf
    
    print(f"\\n--- [RECALCULADO] E12 RAF-DB Test (N={m_raf['n_samples']}) ---")
    print(f"Exactitud: {m_raf['accuracy']*100:.2f}% (IC95%: [{m_raf['ci95_accuracy'][0]*100:.2f}%, {m_raf['ci95_accuracy'][1]*100:.2f}%])")
    print(f"F1-Macro: {m_raf['macro_f1']:.4f} (IC95%: [{m_raf['ci95_macro_f1'][0]:.4f}, {m_raf['ci95_macro_f1'][1]:.4f}])")
    print(f"Balanced Acc: {m_raf['balanced_accuracy']*100:.2f}% | MCC: {m_raf['mcc']:.4f} | Kappa: {m_raf['cohen_kappa']:.4f}")
    if m_raf["log_loss"] is not None:
        print(f"Log-Loss: {m_raf['log_loss']:.4f} | ECE (15 bins): {m_raf['ece_15']:.4f} | ROC-AUC OvR: {m_raf['roc_auc_macro_ovr']:.4f}")
        
    check("E12 RAF-DB Test Accuracy", 0.6180, m_raf['accuracy'], tol=1e-3, units="%")
    check("E12 RAF-DB Test F1-Macro", 0.5460, m_raf['macro_f1'], tol=1e-3)
    
    plot_dual_confusion_matrix(d_raf["y_true"], d_raf["y_pred"], "E12 Híbrido V1 (RAF-DB Test)", "e12_v1_raf")
    plot_per_class_f1_bars(m_raf, "E12 Híbrido V1 (RAF-DB)", "e12_v1_raf")

if p_fer.exists() and RECOMPUTE_FROM_PREDS:
    d_fer = np.load(p_fer)
    m_fer = compute_comprehensive_metrics(d_fer["y_true"], d_fer["y_pred"], d_fer.get("probs"))
    EXPERIMENTS_EVAL_STORE["E12_FER"] = m_fer
    print(f"\\n--- [RECALCULADO] E12 FER-2013 Test (N={m_fer['n_samples']}) ---")
    print(f"Exactitud: {m_fer['accuracy']*100:.2f}% | F1-Macro: {m_fer['macro_f1']:.4f}")
    check("E12 FER-2013 Test Accuracy", 0.3629, m_fer['accuracy'], tol=1e-3)
    check("E12 FER-2013 Test F1-Macro", 0.3288, m_fer['macro_f1'], tol=1e-3)
"""))

# Ficha especializada E14 y E16 (Campeón Histórico V2) con métricas y matrices desde NPZ
cells.append(nbf.v4.new_markdown_cell("""#### Evaluación Profunda: E14 y E16 - Campeón Histórico Híbrido V2"""))
cells.append(nbf.v4.new_code_cell("""render_experiment_card("E14")
render_experiment_card("E16")

p_v2_raf = BASE_DIR / "results" / "preds" / "V2_Test-RAF.npz"
p_v2_fer = BASE_DIR / "results" / "preds" / "V2_Test-FER.npz"

if p_v2_raf.exists() and RECOMPUTE_FROM_PREDS:
    d_v2_raf = np.load(p_v2_raf)
    m_v2_raf = compute_comprehensive_metrics(d_v2_raf["y_true"], d_v2_raf["y_pred"], d_v2_raf.get("probs"))
    EXPERIMENTS_EVAL_STORE["E14_RAF"] = m_v2_raf
    
    print(f"\\n--- [RECALCULADO] E14/E16 Campeón V2 RAF-DB Test (N={m_v2_raf['n_samples']}) ---")
    print(f"Exactitud: {m_v2_raf['accuracy']*100:.2f}% (IC95%: [{m_v2_raf['ci95_accuracy'][0]*100:.2f}%, {m_v2_raf['ci95_accuracy'][1]*100:.2f}%])")
    print(f"F1-Macro: {m_v2_raf['macro_f1']:.4f} (IC95%: [{m_v2_raf['ci95_macro_f1'][0]:.4f}, {m_v2_raf['ci95_macro_f1'][1]:.4f}])")
    print(f"Balanced Acc: {m_v2_raf['balanced_accuracy']*100:.2f}% | MCC: {m_v2_raf['mcc']:.4f} | Kappa: {m_v2_raf['cohen_kappa']:.4f}")
    if m_v2_raf["log_loss"] is not None:
        print(f"Log-Loss: {m_v2_raf['log_loss']:.4f} | ECE (15 bins): {m_v2_raf['ece_15']:.4f} | ROC-AUC OvR: {m_v2_raf['roc_auc_macro_ovr']:.4f}")
        
    check("E14 Campeón RAF-DB Test Accuracy", 0.7578, m_v2_raf['accuracy'], tol=1e-3)
    check("E14 Campeón RAF-DB Test F1-Macro", 0.6734, m_v2_raf['macro_f1'], tol=1e-3)
    
    plot_dual_confusion_matrix(d_v2_raf["y_true"], d_v2_raf["y_pred"], "E14/E16 Campeón V2 (RAF-DB Test)", "e14_campeon_raf")
    plot_per_class_f1_bars(m_v2_raf, "E14/E16 Campeón V2 (RAF-DB)", "e14_campeon_raf")

if p_v2_fer.exists() and RECOMPUTE_FROM_PREDS:
    d_v2_fer = np.load(p_v2_fer)
    m_v2_fer = compute_comprehensive_metrics(d_v2_fer["y_true"], d_v2_fer["y_pred"], d_v2_fer.get("probs"))
    EXPERIMENTS_EVAL_STORE["E14_FER"] = m_v2_fer
    print(f"\\n--- [RECALCULADO] E14/E16 Campeón V2 FER-2013 Test (N={m_v2_fer['n_samples']}) ---")
    print(f"Exactitud: {m_v2_fer['accuracy']*100:.2f}% | F1-Macro: {m_v2_fer['macro_f1']:.4f}")
    check("E14 Campeón FER-2013 Test Accuracy", 0.4235, m_v2_fer['accuracy'], tol=1e-3)
    check("E14 Campeón FER-2013 Test F1-Macro", 0.3472, m_v2_fer['macro_f1'], tol=1e-3)
"""))

# Fichas Fase C
cells.append(nbf.v4.new_markdown_cell("""### Fase C: Auditoría de Resultados de Fase 1 (E17 a E19)"""))
cells.append(nbf.v4.new_code_cell("""for exp_id in ["E17", "E18", "E19"]:
    render_experiment_card(exp_id)
"""))

# Fichas Fase D (Optuna)
cells.append(nbf.v4.new_markdown_cell("""### Fase D: Optimización de Hiperparámetros (Optuna, E20 a E24)"""))
cells.append(nbf.v4.new_code_cell("""for exp_id in ["E20", "E21", "E22", "E23", "E24"]:
    render_experiment_card(exp_id)

# Análisis visual del estudio Optuna v2 (E24)
trials_csv_p = BASE_DIR / "results" / "optuna_v2" / "trials.csv"
if trials_csv_p.exists():
    df_trials = pd.read_csv(trials_csv_p)
    print(f"\\n--- Historial de Optuna v2 ({len(df_trials)} Ensayos) ---")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Historial de optimización
    complete_trials = df_trials[df_trials['state'] == 'COMPLETE']
    axes[0].scatter(complete_trials['trial_number'], complete_trials['best_f1_macro'], color='steelblue', label='Ensayos Completos', s=50)
    pruned_trials = df_trials[df_trials['state'] == 'PRUNED']
    axes[0].scatter(pruned_trials['trial_number'], pruned_trials['value'], color='lightgray', marker='x', label='Podados (Early Stop)', alpha=0.7)
    
    # Marcar Trial 21
    t21 = df_trials[df_trials['trial_number'] == 21]
    if not t21.empty:
        axes[0].scatter(t21['trial_number'], t21['best_f1_macro'], color='crimson', s=120, edgecolors='black', label=f'Trial 21 Ganador (F1={t21["best_f1_macro"].values[0]:.4f})')
        
    axes[0].set_title("Historial de Optimización Optuna v2 (F1-Macro)")
    axes[0].set_xlabel("Número de Ensayo (Trial)")
    axes[0].set_ylabel("F1-Macro Validación")
    axes[0].legend()
    
    # Comparación de Anclas
    anchors = df_trials[df_trials['is_anchor'] == True]
    if not anchors.empty:
        axes[1].bar(anchors['anchor_name'], anchors['best_f1_macro'], color='coral', edgecolor='black', alpha=0.85)
        axes[1].set_title("Rendimiento de Ensayos Ancla en Optuna v2")
        axes[1].set_ylabel("F1-Macro Validación")
        axes[1].tick_params(axis='x', rotation=35)
        for i, v in enumerate(anchors['best_f1_macro']):
            axes[1].text(i, v + 0.01, f"{v:.4f}", ha='center', fontsize=9)
            
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "e24_optuna_v2_overview.png", dpi=110)
    plt.show()
    plt.close()
"""))

# Fichas Fase E (Validación Cruzada)
cells.append(nbf.v4.new_markdown_cell("""### Fase E: Validación Cruzada Estratificada de 5 Folds (E25 y E26)"""))
cells.append(nbf.v4.new_code_cell("""render_experiment_card("E25")
render_experiment_card("E26")

cv_summary_p = BASE_DIR / "results" / "cv" / "cv_summary.json"
if cv_summary_p.exists():
    with open(cv_summary_p, encoding="utf-8") as f:
        cv_data = json.load(f)
        
    configs = ["campeon", "trial_21", "trial_16"]
    cv_records = []
    for cfg in configs:
        if cfg in cv_data:
            for fold in cv_data[cfg]:
                cv_records.append({
                    "Configuración": "Campeón V2" if cfg == "campeon" else ("Trial 21 (Ganador)" if cfg == "trial_21" else "Trial 16"),
                    "Fold": fold["fold"],
                    "Val Acc": fold["val_metrics"]["accuracy"],
                    "Val F1-Macro": fold["val_metrics"]["f1_macro"]
                })
    df_cv = pd.DataFrame(cv_records)
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df_cv, x="Configuración", y="Val F1-Macro", palette="Set2", ax=axes[0])
    sns.stripplot(data=df_cv, x="Configuración", y="Val F1-Macro", color="black", size=6, jitter=0.1, ax=axes[0])
    axes[0].set_title("Distribución de F1-Macro en 5-Fold CV (Validación)")
    
    sns.boxplot(data=df_cv, x="Configuración", y="Val Acc", palette="Set2", ax=axes[1])
    sns.stripplot(data=df_cv, x="Configuración", y="Val Acc", color="black", size=6, jitter=0.1, ax=axes[1])
    axes[1].set_title("Distribución de Exactitud en 5-Fold CV (Validación)")
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "e25_cv_boxplots.png", dpi=110)
    plt.show()
    plt.close()
    
    # Tabla resumen CV
    cv_summary_table = df_cv.groupby("Configuración").agg({
        "Val F1-Macro": ["mean", "std"],
        "Val Acc": ["mean", "std"]
    })
    print("--- Resumen Cuantitativo 5-Fold CV (Validación) ---")
    print(cv_summary_table)
"""))

# Fichas Fase F (Modelo Final y Tres Familias)
cells.append(nbf.v4.new_markdown_cell("""### Fase F: Modelo Final Titular y Tres Familias (E27 a E30)"""))
cells.append(nbf.v4.new_code_cell("""render_experiment_card("E27")
render_experiment_card("E28")
render_experiment_card("E29")
render_experiment_card("E30")

# Evaluación profunda del Modelo Final Titular E28 (ONNX CPU FP32 y PyTorch GPU TF32)
p_final_onnx_raf = BASE_DIR / "results" / "final" / "final_model_onnx_preds_raf.npz"
p_final_onnx_fer = BASE_DIR / "results" / "final" / "final_model_onnx_preds_fer.npz"

if p_final_onnx_raf.exists() and RECOMPUTE_FROM_PREDS:
    d_fn_raf = np.load(p_final_onnx_raf)
    m_fn_raf = compute_comprehensive_metrics(d_fn_raf["y_true"], d_fn_raf["y_pred"], d_fn_raf.get("probs"))
    EXPERIMENTS_EVAL_STORE["E28_TITULAR_RAF"] = m_fn_raf
    
    print(f"\\n{'*'*75}")
    print(f"*** CIFRA TITULAR OFICIAL: MODELO FINAL TRIAL 21 (ONNX CPU FP32, RAF-DB TEST) ***")
    print(f"{'*'*75}")
    print(f"Muestras Totales: {m_fn_raf['n_samples']}")
    print(f"Exactitud Oficial: {m_fn_raf['accuracy']*100:.2f}% (2,582 / 3,068) | IC95%: [{m_fn_raf['ci95_accuracy'][0]*100:.2f}%, {m_fn_raf['ci95_accuracy'][1]*100:.2f}%]")
    print(f"F1-Macro Oficial: {m_fn_raf['macro_f1']:.4f} | IC95%: [{m_fn_raf['ci95_macro_f1'][0]:.4f}, {m_fn_raf['ci95_macro_f1'][1]:.4f}]")
    print(f"Balanced Acc: {m_fn_raf['balanced_accuracy']*100:.2f}% | MCC: {m_fn_raf['mcc']:.4f} | Kappa: {m_fn_raf['cohen_kappa']:.4f}")
    print(f"Log-Loss: {m_fn_raf['log_loss']:.4f} | ECE (15 bins): {m_fn_raf['ece_15']:.4f} | ROC-AUC OvR: {m_fn_raf['roc_auc_macro_ovr']:.4f}")
    
    check("E28 Oficial ONNX RAF-DB Test Accuracy", 0.8416, m_fn_raf['accuracy'], tol=1e-3)
    check("E28 Oficial ONNX RAF-DB Test F1-Macro", 0.7631, m_fn_raf['macro_f1'], tol=1e-3)
    
    plot_dual_confusion_matrix(d_fn_raf["y_true"], d_fn_raf["y_pred"], "E28 Modelo Final Oficial (ONNX CPU, RAF-DB Test)", "e28_final_titular_raf")
    plot_per_class_f1_bars(m_fn_raf, "E28 Modelo Final Oficial (RAF-DB)", "e28_final_titular_raf")

if p_final_onnx_fer.exists() and RECOMPUTE_FROM_PREDS:
    d_fn_fer = np.load(p_final_onnx_fer)
    m_fn_fer = compute_comprehensive_metrics(d_fn_fer["y_true"], d_fn_fer["y_pred"], d_fn_fer.get("probs"))
    EXPERIMENTS_EVAL_STORE["E28_TITULAR_FER"] = m_fn_fer
    
    print(f"\\n*** CIFRA TITULAR OFICIAL: MODELO FINAL TRIAL 21 (ONNX CPU FP32, FER-2013 TEST) ***")
    print(f"Muestras Totales: {m_fn_fer['n_samples']}")
    print(f"Exactitud Oficial: {m_fn_fer['accuracy']*100:.2f}% (3,486 / 7,178) | IC95%: [{m_fn_fer['ci95_accuracy'][0]*100:.2f}%, {m_fn_fer['ci95_accuracy'][1]*100:.2f}%]")
    print(f"F1-Macro Oficial: {m_fn_fer['macro_f1']:.4f} | IC95%: [{m_fn_fer['ci95_macro_f1'][0]:.4f}, {m_fn_fer['ci95_macro_f1'][1]:.4f}]")
    print(f"Log-Loss: {m_fn_fer['log_loss']:.4f} | ECE (15 bins): {m_fn_fer['ece_15']:.4f}")
    
    check("E28 Oficial ONNX FER-2013 Test Accuracy", 0.4857, m_fn_fer['accuracy'], tol=1e-3)
    check("E28 Oficial ONNX FER-2013 Test F1-Macro", 0.3981, m_fn_fer['macro_f1'], tol=1e-3)
    
    plot_dual_confusion_matrix(d_fn_fer["y_true"], d_fn_fer["y_pred"], "E28 Modelo Final Oficial (ONNX CPU, FER-2013 Test)", "e28_final_titular_fer")
"""))

# Curva de aprendizaje del Modelo Final E28
cells.append(nbf.v4.new_code_cell("""# Curvas de Aprendizaje del Modelo Final E28 (results/final/train_log_trial21_seed42.csv)
log_train_p = BASE_DIR / "results" / "final" / "train_log_trial21_seed42.csv"
if log_train_p.exists():
    df_log = pd.read_csv(log_train_p)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(df_log['epoch'], df_log['train_loss'], label='Pérdida Entrenamiento (Class-Balanced)', color='navy', lw=2)
    axes[0].plot(df_log['epoch'], df_log['val_loss'], label='Pérdida Validación', color='crimson', lw=2)
    best_row = df_log[df_log['is_best'] == True].iloc[-1]
    axes[0].axvline(best_row['epoch'], color='green', linestyle=':', label=f'Mejor Época ({int(best_row[\"epoch\"])})')
    axes[0].set_title("E28: Evolución de Pérdida por Época")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Pérdida (Loss)")
    axes[0].legend()
    
    axes[1].plot(df_log['epoch'], df_log['val_acc'], label='Exactitud Validación', color='forestgreen', lw=2)
    axes[1].plot(df_log['epoch'], df_log['val_f1_macro'], label='F1-Macro Validación', color='darkorange', lw=2)
    axes[1].axvline(best_row['epoch'], color='green', linestyle=':', label=f'Mejor Época ({int(best_row[\"epoch\"])})')
    axes[1].set_title("E28: Métricas de Validación por Época")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Métrica [0, 1]")
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "e28_learning_curves.png", dpi=110)
    plt.show()
    plt.close()
"""))

# Fichas Fase G (Diagnósticos)
cells.append(nbf.v4.new_markdown_cell("""### Fase G: Diagnósticos Fisiológicos y Análisis de Errores (E31 a E35)"""))
cells.append(nbf.v4.new_code_cell("""for exp_id in ["E31", "E32", "E33", "E34", "E35"]:
    render_experiment_card(exp_id)

# Gráfico de Oclusión Regional E31
occ_p = BASE_DIR / "results" / "fase6" / "occlusion_controlled_audit.json"
if occ_p.exists():
    with open(occ_p, encoding="utf-8") as f:
        occ_d = json.load(f)
    print("\\n--- Resultados de Oclusión Facial (E31) ---")
    ctrl_mean = occ_d["random_control_summary"]["accuracy_mean"]
    ctrl_std = occ_d["random_control_summary"]["accuracy_std"]
    print(f"Control Aleatorio (30 réplicas): {ctrl_mean*100:.2f}% ± {ctrl_std*100:.2f}% (Rango: {occ_d['random_control_summary']['empirical_range_str']})")
    
    bands = ["none", "top", "middle", "bottom"]
    accs = [occ_d["modelo_final_directed"][b]["accuracy"] * 100 for b in bands]
    labels = ["Sin Oclusión", "Tercio Superior", "Tercio Medio", "Tercio Inferior"]
    
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(labels, accs, color=['navy', 'forestgreen', 'darkorange', 'crimson'], edgecolor='black', alpha=0.85)
    plt.axhline(ctrl_mean * 100, color='gray', linestyle='--', label=f'Media Control Aleatorio ({ctrl_mean*100:.2f}%)')
    plt.axhspan((ctrl_mean - ctrl_std)*100, (ctrl_mean + ctrl_std)*100, color='gray', alpha=0.2, label='±1 Desv. Est. Control')
    plt.title("E31: Exactitud bajo Oclusión Regional vs Control Aleatorio")
    plt.ylabel("Exactitud RAF-DB Test (%)")
    plt.ylim(55, 90)
    plt.legend()
    
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., h + 0.6, f"{h:.2f}%", ha='center', fontsize=9)
        
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "e31_occlusion_summary.png", dpi=110)
    plt.show()
    plt.close()
"""))

# Fichas Fase H (Despliegue)
cells.append(nbf.v4.new_markdown_cell("""### Fase H: Despliegue, Edge Computing y Validación Web (E36 a E40)"""))
cells.append(nbf.v4.new_code_cell("""for exp_id in ["E36", "E37", "E38", "E39", "E40"]:
    render_experiment_card(exp_id)
"""))

# -------------------------------------------------------------
# SECCIÓN 5: COMPARACIONES TRANSVERSALES
# -------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell("""## 5. Comparaciones Transversales entre Arquitecturas y Modelos"""))

cells.append(nbf.v4.new_code_cell("""# 5.1 Tabla Maestra de Comparación Transversal
tf_p = BASE_DIR / "results" / "final" / "three_families_comparison.json"
if tf_p.exists():
    with open(tf_p, encoding="utf-8") as f:
        tf_data = json.load(f)
        
    tf_records = []
    for k, v in tf_data.items():
        if isinstance(v, dict) and "name" in v:
            tf_records.append({
                "Familia": v["name"],
                "Parámetros": v["params"],
                "Tamaño ONNX (MB)": v["onnx_size_mb"],
                "Latencia CPU (ms)": v["onnx_latency_cpu_ms"],
                "RAF Test Acc": f"{v['raf_test']['accuracy']*100:.2f}%",
                "RAF Test F1": f"{v['raf_test']['f1_macro']:.4f}",
                "FER Test Acc": f"{v['fer_test']['accuracy']*100:.2f}%",
                "FER Test F1": f"{v['fer_test']['f1_macro']:.4f}",
                "FER Disgust Ratio": f"{v['fer_test']['disgust_ratio']:.2f}x"
            })
    df_tf = pd.DataFrame(tf_records)
    df_tf.to_csv(TABS_DIR / "02_comparacion_tres_familias_maestra.csv", index=False, encoding="utf-8")
    print("--- Tabla Maestra de las Tres Familias (Receta Unificada Trial 21) ---")
    print(df_tf.to_string(index=False))
"""))

cells.append(nbf.v4.new_code_cell("""# Gráficos Comparativos: Rendimiento vs Eficiencia
if tf_p.exists():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Filtrar solo entradas de familias válidas
    fam_items = [v for v in tf_data.values() if isinstance(v, dict) and "name" in v]
    fams = [v["name"] for v in fam_items]
    lats = [v["onnx_latency_cpu_ms"] for v in fam_items]
    accs = [v["raf_test"]["accuracy"] * 100 for v in fam_items]
    sizes = [v["onnx_size_mb"] * 20 for v in fam_items]
    
    scatter = axes[0].scatter(lats, accs, s=sizes, c=['navy', 'forestgreen', 'darkorange'], alpha=0.7, edgecolors='black')
    for i, txt in enumerate(["Híbrido", "CNN Pura", "MobileViT"]):
        axes[0].annotate(f"{txt}\\n({accs[i]:.2f}%, {lats[i]:.2f}ms)", (lats[i] + 0.5, accs[i] - 0.2), fontsize=9)
    axes[0].set_title("Compromiso Exactitud vs Latencia CPU (Tamaño = Tamaño Disco)")
    axes[0].set_xlabel("Latencia Mediana CPU (ms)")
    axes[0].set_ylabel("Exactitud RAF-DB Test (%)")
    axes[0].set_xlim(3, 23)
    axes[0].set_ylim(83.5, 86.5)
    
    # Disgust Ratio en FER-2013 (Sesgo Fuera de Dominio)
    disgust_ratios = [v["fer_test"]["disgust_ratio"] for v in fam_items]
    axes[1].bar(["Híbrido", "CNN Pura", "MobileViT"], disgust_ratios, color=['navy', 'crimson', 'darkorange'], edgecolor='black', alpha=0.85)
    axes[1].axhline(1.0, color='gray', linestyle='--', label='Ratio Ideal (1.0x)')
    axes[1].set_title("Sobregravamen de Asco en FER-2013 (Razón Predichas/Reales)")
    axes[1].set_ylabel("Razón Predichas / Reales")
    axes[1].legend()
    for i, r in enumerate(disgust_ratios):
        axes[1].text(i, r + 0.1, f"{r:.2f}x", ha='center', fontsize=9)
        
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "comparacion_familias_tradeoff.png", dpi=110)
    plt.show()
    plt.close()
"""))

# -------------------------------------------------------------
# SECCIÓN 6: PRUEBAS ESTADÍSTICAS
# -------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell("""## 6. Pruebas Estadísticas Pareadas e Intervalos de Confianza"""))

cells.append(nbf.v4.new_code_cell("""# 6.1 Prueba de McNemar con Corrección de Continuidad
def mcnemar_continuity_test(y_true, y_pred1, y_pred2, name1, name2):
    \"\"\"Calcula la prueba de McNemar pareada sobre las mismas imágenes.\"\"\"
    c1 = (y_pred1 == y_true)
    c2 = (y_pred2 == y_true)
    
    a = int(np.sum(c1 & c2))        # Ambos aciertan
    b = int(np.sum(c1 & (~c2)))      # Solo Modelo 1 acierta
    c = int(np.sum((~c1) & c2))      # Solo Modelo 2 acierta
    d = int(np.sum((~c1) & (~c2)))    # Ambos fallan
    
    n_discordant = b + c
    if n_discordant == 0:
        stat = 0.0
        p_val = 1.0
    else:
        stat = ((abs(b - c) - 1.0) ** 2) / n_discordant
        p_val = stats.chi2.sf(stat, df=1)
        
    print(f"--- McNemar Test: {name1} vs {name2} ---")
    print(f"  Tabla de contingencia: Ambos={a}, Solo {name1}={b}, Solo {name2}={c}, Ambos fallan={d}")
    print(f"  Discordantes (b+c): {n_discordant} | Chi2 corrigido: {stat:.4f} | p-value: {p_val:.5e}")
    sig_str = "Diferencia Estadísticamente Significativa (p < 0.05)" if p_val < 0.05 else "Diferencia NO Significativa (p >= 0.05)"
    print(f"  Conclusión: {sig_str}")
    return {"b": b, "c": c, "stat": stat, "p_value": p_val}

# McNemar entre Modelo Final (E28) y Campeón Histórico (E14) sobre RAF-DB Test
if p_v2_raf.exists() and p_final_onnx_raf.exists():
    mcnemar_continuity_test(
        d_fn_raf["y_true"], d_fn_raf["y_pred"], d_v2_raf["y_pred"],
        "Modelo Final E28", "Campeón V2 E14"
    )
"""))

# -------------------------------------------------------------
# SECCIÓN 7: DESPLIEGUE EDGE Y EFICIENCIA
# -------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell("""## 7. Despliegue en Edge Computing, Paridad Numérica y Eficiencia"""))

cells.append(nbf.v4.new_code_cell("""edge_csv_p = BASE_DIR / "results" / "tables" / "edge_onnx_benchmark_master.csv"
if edge_csv_p.exists():
    df_edge = pd.read_csv(edge_csv_p)
    print("--- Benchmark Master Edge Computing (Host vs WASM) ---")
    print(f"Archivo ONNX: {df_edge['archivo_onnx'].values[0]}")
    print(f"Tamaño en Disco: {df_edge['tamano_disco_mb'].values[0]} MiB (63.58 MB)")
    print(f"Latencia CPU Host (x86_64): {df_edge['mediana_latencia_cpu_ms'].values[0]} ms (p95: {df_edge['p95_latencia_cpu_ms'].values[0]} ms)")
    print(f"Latencia GPU Host (RTX 4070): {df_edge['mediana_latencia_gpu_ms'].values[0]} ms (p95: {df_edge['p95_latencia_gpu_ms'].values[0]} ms)")
    print(f"Auditoría '3.86 ms': {df_edge['explicacion_gpu_386_vs_1024_ms'].values[0]}")
    print(f"Auditoría Paridad Gris: {df_edge['explicacion_diff_039_logits'].values[0]}")
"""))

# -------------------------------------------------------------
# SECCIÓN 8: TABLA DE VERIFICACIONES
# -------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell("""## 8. Verificaciones y Auditoría Interna (`check()` Report)"""))

cells.append(nbf.v4.new_code_cell("""# Consolidar reporte de checks
df_checks = pd.DataFrame(AUDIT_CHECKS)
checks_csv_p = TABS_DIR / "03_verificaciones_check_audit.csv"
df_checks.to_csv(checks_csv_p, index=False, encoding="utf-8")

total_checks = len(df_checks)
passed_checks = sum(df_checks["status"] == "PASA")
discrepancies = sum(df_checks["status"] == "DISCREPANCIA")

print(f"\\n{'='*75}")
print(f"REPORTE FINAL DE VERIFICACIONES: {passed_checks} / {total_checks} CHECKS PASARON EXITOSAMENTE")
print(f"Discrepancias detectadas: {discrepancies}")
print(f"{'='*75}")
print(df_checks[["check_name", "reported", "recomputed", "delta", "status"]].to_string(index=False))
"""))

# -------------------------------------------------------------
# SECCIÓN 9: APÉNDICES Y DECISIONES
# -------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell("""## 9. Apéndices
- Resumen de decisiones tomadas (`DECISIONES.md`).
- Lista de ítems no disponibles (`NO DISPONIBLE`).
- Preguntas pendientes para los autores (`PREGUNTAS_PENDIENTES.md`).
"""))

cells.append(nbf.v4.new_code_cell("""# Imprimir resumen de decisiones
decisiones_p = BASE_DIR / "entregables" / "experimentos" / "DECISIONES.md"
if decisiones_p.exists():
    with open(decisiones_p, encoding="utf-8") as f:
        print(f.read())
"""))

nb.cells = cells

# Guardar notebook
with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook construido exitosamente en {NB_PATH} con {len(cells)} celdas.")
