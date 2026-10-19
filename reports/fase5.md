# Fase 5: Modelo Final Desplegable, Comparación de Familias y Benchmark Edge

**Estado:** BORRADOR PARA REVISIÓN
**Regla R1:** Datos extraídos de `results/final/final_model_metrics.json`, `results/tables/edge_onnx_benchmark_master.csv`, `results/final/confusion_matrices_three_families.json`, `results/final/three_families_statistical_comparison.json` (procedencia no verificada), `results/final/node_web_compat_report.json`, `results/final/web_grayscale_evaluation.json` (procedencia no verificada) y `results/environment.json`.

## Fase 5.1 — Modelo Final de la Arquitectura Seleccionada (Bloque C1)

### Hiperparámetros Leídos Dinámicamente desde `results/optuna_v2/trials.csv` (Configuración PyTorch GPU)
| Hiperparámetro | Valor Exacto Float | Protocolo |
| :--- | :--- | :--- |
| `lr_backbone` | 0.00033135906021 | AdamW backbone |
| `lr_head` | 0.00035355720201 | AdamW head |
| `weight_decay` | 0.02286497624154 | Regularización L2 |
| `dropout` | 0.35513205617283 | Head dropout |
| `loss_type` | class_balanced | Class-Balanced Loss |
| `beta` | 0.97452547061382 | Número efectivo de muestras |
| `w_surprise_mult` | 1.57996710868262 | Penalización adicional en Sorpresa |
| `label_smoothing` | 0.10069552272400 | Suavizado de etiquetas |
| `scheduler` | plateau | ReduceLROnPlateau sobre val_acc |
| `max_epochs` | 35 | Épocas máximas planificadas |
| `patience` | 6 | Paciencia de Early Stopping sobre val_f1_macro |
| `seed` | 42 | Semilla determinista canónica |

### Registro Época por Época y Tiempo Real de Entrenamiento
- **Épocas Planificadas:** 35 épocas máximas.
- **Épocas Ejecutadas:** 30 épocas (Early Stopping ejecutado tras 6 épocas consecutivas sin mejora).
- **Mejor Checkpoint Restaurado:** **Época 24**.
- **Tiempo Real de GPU:** 27.17 minutos (1629.97 s en NVIDIA RTX 4070 Laptop GPU).

### Rendimiento Oficial del Modelo Final (Inferencia ONNX CPU FP32)
- **Exactitud Oficial RAF-DB Test (Inferencia ONNX CPU FP32):** **84.16%** | F1-Macro: **0.7631** | Log-Loss: 0.5260 | ECE: 0.0369.
- **Exactitud Oficial FER-2013 Test (Inferencia ONNX CPU FP32):** **48.57%** | F1-Macro: **0.3981** | Log-Loss: 1.9210 | ECE: 0.3101.
- **Cifras Oficiales:** Las métricas de este modelo único reentrenado bajo inferencia ONNX CPU FP32 son las cifras titulares oficiales de la tesis; la validación cruzada por folds se reporta como evidencia de estabilidad metodológica.

## Fase 5.2 — Comparación de Familias con Protocolo Idéntico (Bloques C3, E4, F1, F7)

Se evaluaron las tres familias bajo **receta idéntica sin tuning específico para CNN/ViT**:
- Método unificado de conteo de parámetros: `sum(p.numel() for p in model.parameters())` en PyTorch.
- Separación explícita entre **épocas ejecutadas** (detención por early stopping) y **mejor época** (checkpoint restaurado):
- **Unidad de Disco ONNX:** Etiquetada explícitamente en MiB y MB decimal.

### Tabla de Comparación de Tres Familias (Inferencia ONNX CPU FP32)
| Familia | Parámetros Totales | Entrenables Etapa A | Épocas Ejecutadas | Mejor Época | Tamaño ONNX | Latencia CPU Nativa (ms) | RAF Acc / F1 | FER Acc / F1 | FER Disgust Ratio | FER Surprise Ratio |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Híbrido (EfficientNet-B0 + Transformer)** | 15,889,283 | 11,881,735 | 30 | 24 | 60.63 MiB (63.58 MB) | 8.68 ms | 84.16% / 0.7631 | 48.57% / 0.3981 | 3.37x | 2.22x |
| **CNN Pura (EfficientNet-B0)** | 4,016,515 | 8,967 | 32 | 26 | 15.31 MiB (16.05 MB) | 5.30 ms | 85.92% / 0.7790 | 49.12% / 0.3944 | 4.58x | 2.26x |
| **ViT (MobileViT-small)** | 4,942,119 | 4,942,119 | 21 | 15 | 19.13 MiB (20.06 MB) | 19.21 ms | 84.65% / 0.7569 | 47.17% / 0.3824 | 3.83x | 2.27x |

### Tasas de Confusión Reconciliadas y F1 por Clase Emocional (Inferencia ONNX CPU FP32)
Se presentan las tasas auditadas como fracción $k/N$ y porcentaje reconciliadas formalmente con el soporte real de Neutral en FER ($N=1233$):
| Familia | Neutral -> Disgust (RAF / FER) | Neutral -> Surprise (RAF / FER) | F1 Disgust (RAF / FER) | F1 Surprise (RAF / FER) |
| :--- | :--- | :--- | :--- | :--- |
| **Híbrido (EfficientNet-B0 + Transformer)** | 23/680 (3.38%) / 51/1233 (4.14%) | 16/680 (2.35%) / 198/1233 (16.06%) | 0.5619 / 0.2021 | 0.8437 / 0.5295 |
| **CNN Pura (EfficientNet-B0)** | 13/680 (1.91%) / 63/1233 (5.11%) | 21/680 (3.09%) / 210/1233 (17.03%) | 0.6174 / 0.1551 | 0.8435 / 0.5375 |
| **ViT (MobileViT-small)** | 15/680 (2.21%) / 58/1233 (4.70%) | 23/680 (3.38%) / 187/1233 (15.17%) | 0.5338 / 0.1791 | 0.8299 / 0.5228 |

### Comparación Inferencial McNemar y Bootstrap Pareado (CNN Pura vs Híbrido)
- **RAF-DB Test (In-Domain):**
  * Diferencia de exactitud: **+1.76 pp** a favor de CNN (85.92% vs 84.16%).
  * Intervalo de confianza Bootstrap pareado 95% ($B=1000$, semilla fija 42): **[+0.62 pp, +3.00 pp]**.
  * Test de McNemar (con corrección de continuidad): $\chi^2 = 8.17$, **$p = 0.0043$** (significativo al 5%).
- **FER-2013 Test (Cross-Domain):**
  * Diferencia de exactitud puntual: **+0.56 pp** (49.12% vs 48.57%).
  * Intervalo de confianza Bootstrap pareado 95% ($B=1000$, semilla fija 42): **[-0.29 pp, +1.42 pp]**.
  * Test de McNemar (con corrección de continuidad): $\chi^2 = 1.44$, **$p = 0.2296$** (no significativo).
- **Declaración de Auditoría Metodológica:** En FER-2013 la diferencia puntual (+0.56 pp) **se encuentra dentro del intervalo de confianza que cruza el cero**, por lo que no es estadísticamente significativa ni atribuible a la arquitectura. Asimismo, la CNN pura presentó **métricas desfavorables críticas en FER**: una sobrepredicción más severa de Disgust (**4.58x** frente a **3.37x** del híbrido bajo inferencia ONNX CPU FP32) y un menor F1-macro (**0.3944** frente a **0.3981**). Se declara explícitamente que cada familia cuenta con **una única semilla evaluada (42)**, y que diferencias de magnitud inferior a la variabilidad estocástica observada entre semillas no permiten afirmar una ventaja generalizada.

## Fase 5.3 — Benchmark Edge, Despliegue ONNX y Compatibilidad Web (Bloques C2, E6, E7, F7, F8)

### Tabla Maestra de Despliegue Edge (Inferencia ONNX Runtime CPU FP32 vs PyTorch GPU TF32 vs WASM)
| Parámetro de Despliegue | Valor Verificado en Disco |
| :--- | :--- |
| Archivo ONNX de Inferencia | `models/final/best_model_trial21_seed42.onnx` |
| Precisión Numérica de Exportación | FP32 (no cuantizado) |
| Tamaño del Archivo ONNX (MiB / MB) | **60.63 MiB (63.58 MB)** |
| Tamaño del Archivo ONNX (Bytes) | **63,580,262 bytes** |
| Latencia Mediana CPU Nativa x86_64 | **8.68 ms** |
| Latencia p95 CPU Nativa | **10.76 ms** |
| Rendimiento CPU Nativa (Inferencia) | **115.2 FPS** |
| Latencia Mediana GPU PyTorch (CUDA) | **10.44 ms** |
| Latencia p95 GPU PyTorch | **12.71 ms** |
| Razón de Latencia Empírica GPU/CPU | **1.20x** |
| Latencia Mediana Web WASM Node.js | **118.52 ms** |
| Latencia p95 Web WASM | **123.91 ms** |
| Rendimiento Web WASM Node.js | **8.4 FPS** |
| Paridad Numérica CPU PyTorch vs ONNX (Logits) | **2.58e-05** |
| Paridad Numérica CPU PyTorch vs ONNX (Probs) | **2.98e-07** |
| Discrepancia PyTorch GPU TF32 vs ONNX (Logits) | **0.0102** |

**Notas Técnicas y Trazabilidad de Entornos:**
- **Trazabilidad de Archivo:** El modelo oficial `models/final/best_model_trial21_seed42.onnx` ocupa 60.63 MiB (63.58 MB, 63,580,262 bytes).
- **Versiones de Ejecución y Hardware:** En entorno nativo se empleó ONNX Runtime Python 1.27.0 en CPU 12th Gen Intel(R) Core(TM) i7-12700H y GPU NVIDIA GeForce RTX 4070 Laptop GPU. En cliente web (`templates/index.html`) se enlaza `onnxruntime-web@1.14.0` vía CDN.
- **Comparativa CPU vs GPU:** La mediana de CPU x86_64 es 8.68 ms frente a 10.44 ms de GPU (ratio 1.20x; la CPU resulta más rápida por overhead de lanzamiento de kernels en batch unitario).
- **Auditoría de Inferencia Web y Grises:** En `templates/index.html` (línea 466), la fórmula ITU-R BT.601 sobre 300 imágenes causó 1 cambio de clase (0.33%). El rendimiento en navegador real permanece catalogado como **NO VERIFICADO EN NAVEGADOR**.

### Trazabilidad de Paridad Numérica PyTorch vs ONNX (Bloque E6)
- **Discrepancia al inferir en PyTorch GPU con TF32:** El truncamiento de mantisa en formato TF32 genera una discrepancia máxima en logits de **0.0102**.
- **Paridad exacta en CPU FP32:** Al inferir estrictamente en PyTorch CPU FP32 frente a ONNX Runtime CPU, la discrepancia máxima en logits es de **2.58e-05** y en probabilidades de **2.98e-07**, verificando concordancia numérica completa.
- **Discrepancia de 0.3955 en muestra de Disgust:** Reproducida con el modelo histórico `models/best_ft_hibrido_v2.onnx`. En la escala entera PIL la discrepancia es 0 frente a JS, pero en inferencia web persiste una discrepancia de 0.29 logits al emplear la fórmula flotante del cliente HTML.

### Auditoría de Escala de Grises en templates/index.html (Bloque F8)
- **Ubicación y Código:** Línea 466 de `templates/index.html`: `const gray = (0.299*imgData[i*4] + 0.587*imgData[i*4+1] + 0.114*imgData[i*4+2]) / 255.0;`.
- **Fórmula Empleada:** Flotante continua ITU-R BT.601 (`0.299*R + 0.587*G + 0.114*B`).
- **Efecto en Inferencia (300 imágenes):** Desviación máxima de logits = **0.2900**. Se registró exactamente **1 cambio de clase** (0.33%). Conforme a la regla F8, el HTML no se modifica.
