Bitácora interna sin verificación automática; no es fuente de cifras de la tesis

# CHANGELOG de Números, Reconciliaciones y Trazabilidad Empírica

Este documento recopila la trazabilidad detallada de cambios numéricos, reconciliaciones metodológicas y resoluciones de discrepancias entre las versiones previas de los reportes (Ronda G y anteriores) y la versión congelada oficial (Ronda H).

---

## 1. Reconciliación de Hiperparámetros y Métricas de Selección (H1)

- **Discrepancia Previa:** En borradores preliminares existió aparente conflicto entre las cifras `0.7549` y `0.7645` asociadas al Trial 21 de Optuna.
- **Resolución Metodológica:**
  * **0.7549:** Corresponde exactamente al valor del objetivo de optimización bayesiana (`value` en `results/optuna_v2/trials.csv`, fila de Trial 21), calculado como el Macro-F1 en la partición de validación del split canónico 80/20 en la época de mejor desempeño (Época 21).
  * **0.7645:** Corresponde a la Exactitud Balanceada (Balanced Accuracy) sobre el conjunto de prueba externo e independiente RAF-DB Test ($N=3068$) obtenida por el modelo final único reentrenado con los hiperparámetros de T21 (`balanced_accuracy` en `results/final/final_model_metrics.json`).
  * **Diferencia entre métricas:** `0.0000` de inconsistencia. Se trata de dos métricas formalmente distintas sobre particiones distintas.
  * **Paridad de Hiperparámetros:** La comparación campo a campo entre `trials.csv` (Trial 21) y `final_model_metrics.json` confirma coincidencia estricta en los 11 hiperparámetros (`lr_backbone = 0.000331359`, `lr_head = 0.000353557`, `weight_decay = 0.02286498`, `label_smoothing = 0.1006955`, `beta = 0.9745255`, `w_surprise_mult = 1.5799671`, `loss_type = 'class_balanced'`).

---

## 2. Trazabilidad de Pesos de Clase y Conteos de Entrenamiento (H2)

- **Hallazgo Histórico:** En `notebooks/fase2_modelado_evaluacion_v2.ipynb` (Celda 16, líneas 35-37), el modelo Campeón Histórico asignó un vector hardcodeado de conteos:
  ```python
  counts = [5741, 230, 831, 3816, 2244, 577, 1007]
  naive_weights = torch.tensor([1.0 / c for c in counts], dtype=torch.float32)
  naive_weights = naive_weights / naive_weights.sum() * len(counts)
  # Naive Weights: [0.1331, 3.3229, 0.9197, 0.2003, 0.3406, 1.3245, 0.7589]
  ```
- **Conteos Reales del Split Train 80%:** El conjunto de entrenamiento oficial de RAF-DB ($N=9817$) presenta la distribución:
  `[558, 576, 224, 3866, 2010, 1579, 1004]` (Happy = 3,866, Disgust = 576, Fear = 224).
- **Aclaración Metodológica:** En la validación cruzada de 5 folds (`scripts/run_cross_validation.py`), el Campeón CV ya empleó los conteos reales derivados de cada fold de train. Por tanto, la transición de Campeón CV a Trial 21 no representa una corrección de conteos, sino un cambio formal en la función de pérdida (de inverse-frequency agresiva a Class-Balanced casi uniforme con multiplicador de Sorpresa $\times 1.58$).
- **Pesos Efectivos T21:**
  * Con normalización posterior a suma 7.0: `[0.9231, 0.9231, 0.9260, 0.9231, 0.9231, 0.9231, 1.4585]`.
  * En script de entrenamiento con suma previa 7.0 y multiplicador aplicado a clase 6: `[0.9996, 0.9996, 1.0027, 0.9996, 0.9996, 0.9996, 1.5793]` (suma 7.5797).

---

## 3. Vectores por Folds de Validación Cruzada e Independencia (H3)

- **Arreglos de Exactitud por Folds (RAF-DB Test N=3068):**
  * **Trial 21 CV:** `[0.8360, 0.8328, 0.8360, 0.8409, 0.8429]`, Media = `0.8377`.
  * **Campeón CV:** `[0.7930, 0.7901, 0.7797, 0.7992, 0.7627]`, Media = `0.7849`.
  * **Diferencia:** $+0.0528$ ($+5.28$ pp), $t$ pareado $= 7.1756$, $t_{\text{NB}} = 4.7837$, $p_{\text{NB}} = 0.008752$, $p_{\text{Holm}} = 0.122523$.
- **Partición Evaluada:** Se evaluó sobre el conjunto de test externo fijo de RAF-DB ($N=3068$), no sobre el split de validación interno de cada fold. La corrección de Nadeau-Bengio modela la correlación entre estimadores reentrenados.
- **Coincidencia Numérica 0.0441:**
  * Neutral $\rightarrow$ Disgust: conteos de error `[21, 27, 41, 35, 26]`, suma = $150 / 3400 = 0.0441176$.
  * Neutral $\rightarrow$ Surprise: conteos de error `[20, 30, 30, 26, 44]`, suma = $150 / 3400 = 0.0441176$.
  * La divergencia total de los vectores por fold evidencia empíricamente que no existió duplicación de código; la igualdad a 4 decimales es una coincidencia aritmética exacta ($150/3400$).

---

## 4. Recomputación de Tres Familias y Discrepancia de MobileViT (H4)

- **Parámetros Entrenables en Etapa A:**
  * **CNN Pura (EfficientNet-B0):** 4,016,515 totales, **8,967 entrenables** (clasificador lineal en Etapa A con backbone congelado).
  * **Híbrido (EfficientNet-B0 + Transformer):** 15,889,283 totales, **11,881,735 entrenables** (Transformer encoder + clasificador en Etapa A).
  * **MobileViT (MobileViT-small):** 4,942,119 totales, **4,942,119 entrenables** (entrenamiento completo end-to-end).
- **Desempeño ONNX Runtime CPU FP32:**
  * **CNN Pura:** RAF-DB Test 85.92% (F1 0.7790) | FER-2013 Test 49.12% (F1 0.3944).
  * **Híbrido:** RAF-DB Test 84.16% (F1 0.7631) | FER-2013 Test 48.57% (F1 0.3981).
  * **MobileViT Canónico (Grayscale 256x256):** RAF-DB Test 84.65% (F1 0.7569) | FER-2013 Test 47.17% (F1 0.3824).
  * **MobileViT Ronda G (RGB directo sin Grayscale):** RAF-DB Test 80.90% (F1 0.6987).
- **Causa de la Discrepancia de MobileViT en Ronda G:**
  En Ronda G se evaluó accidentalmente MobileViT sin aplicar la conversión a escala de grises de 3 canales con la que fue entrenado, provocando una caída de exactitud de 84.65% a 80.90% [EVIDENCIA: results/final/three_families_statistical_comparison.json:1240]. La evaluación canónica restituye la transformación idéntica al entrenamiento.
- **Prueba de Paridad PyTorch vs ONNX (Flips entre Backends):**
  * RAF-DB Test (2 flips de argmax, $b=2, c=0, b+c=2 \le 2$) [EVIDENCIA: results/final/backend_flips.json:raf_test.flips]:
    - Índice 2258 (clase real Neutral): PyTorch TF32 predice Neutral (acierto); ONNX predice Disgust (margen top-2 ONNX: 0.002728).
    - Índice 2725 (clase real Sad): PyTorch TF32 predice Sad (acierto); ONNX predice Disgust (margen top-2 ONNX: 0.000803).
  * FER-2013 Test (1 flip que altera exactitud, $b=1, c=0, b+c=1 \le 1$, más 4 divergencias de error conjunto) [EVIDENCIA: results/final/backend_flips.json:fer_test.flips]:
    - Índice 219 (clase real Angry): PyTorch TF32 predice Angry (acierto); ONNX predice Neutral (margen top-2 ONNX: 0.000127).
    - Divergencias de error conjunto divergente (ambos modelos fallan): índice 355 (Sad vs Neutral, margen 0.005520), índice 1650 (Surprise vs Happy, margen 0.008309), índice 2452 (Sad vs Disgust, margen 0.000693), índice 7110 (Sad vs Angry, margen 0.007674).

---

## 5. Resolución de Discrepancia 84.22% vs 84.16% (H5)

- **Resultados por Backend en RAF-DB Test ($N=3068$):**
  * PyTorch CPU FP32: 2582/3068 aciertos (**84.16%**).
  * ONNX Runtime CPU FP32: 2582/3068 aciertos (**84.16%**).
  * PyTorch GPU CUDA (con TF32 desactivado): 2582/3068 aciertos (**84.16%**).
  * PyTorch GPU CUDA (con TF32 activado por defecto en GPUs Ampere/Ada): 2584/3068 aciertos (**84.22%**).
- **Causa Técnica:** El modo TensorFloat-32 (TF32) de NVIDIA trunca la mantisa a 10 bits en operaciones de convolución y multiplicación de matrices [EVIDENCIA: results/final/backend_table.json:165]. En dos muestras con márgenes de clasificación extremadamente estrechos ($\Delta \text{logit} < 0.003$), el truncamiento alteró el argmax:
  * Índice 2258 (clase real Neutral): PyTorch TF32 predice Neutral (acierto); CPU FP32 y ONNX predicen Disgust.
  * Índice 2725 (clase real Sad): PyTorch TF32 predice Sad (acierto); CPU FP32 y ONNX predicen Disgust.
- **Cifra Oficial:** Se adopta **84.16%** (2582/3068) como la exactitud oficial reproducible en CPU FP32 y ONNX.

---

## 6. Oclusión Facial, z-scores y MediaPipe (H6)

- **Reconciliación de los Tres z-scores:**
  * $z = +3.26$: Exactitud global con oclusión del Tercio Superior ($77.48\%$ vs control aleatorio $68.84\% \pm 2.65\%$, $(0.7748 - 0.6884) / 0.0265 = +3.26$). Indica menor daño residual que el control aleatorio.
  * $z = -1.35$: Recall de Sorpresa con oclusión del Tercio Inferior ($61.70\%$ vs control aleatorio $71.62\% \pm 7.36\%$, $(0.6170 - 0.7162) / 0.0736 = -1.35$). Caída dentro de 2 sigmas; no se establece dependencia bucal.
  * $z = +2.65$: Recall de Asco con oclusión del Tercio Inferior ($35.63\%$ vs control aleatorio $25.50\% \pm 3.82\%$, $(0.3563 - 0.2550) / 0.0382 = +2.65$).
- **Experimento E1 (Correlación de Spearman):**
  Evaluado sobre los $n=18$ trials completos de `trials.csv`:
  * F1-macro vs $w_{\text{surprise}}$: $r_s = 0.3076, p = 0.2143$.
  * Val Acc vs $w_{\text{surprise}}$: $r_s = 0.3340, p = 0.1755$.
  * No existe correlación estadísticamente significativa.
- **Experimento E3 ($\tau^* = 0.55$):**
  Calibrado sobre el split de validación del 20%. En FER-2013 Test bajo inferencia PyTorch GPU TF32 el ratio de predicción de Disgust aumentó de 3.36x a 3.94x; el recall de Disgust aumentó de 44.14% a 47.75% y F1-macro de 0.3983 a 0.4032. En RAF-DB Test la exactitud cayó de 84.22% a 83.74% [EVIDENCIA: results/fase6/e3_logit_adjustment_results.json:8-13].
- **Detección MediaPipe:**
  Sobre una muestra estratificada de 782 imágenes de RAF-DB test, MediaPipe FaceMesh detectó 216 rostros (tasa: 27.6% = 216/782). El 76.25% de los landmarks oculares se concentraron en el tercio medio ($y$ mediana $= 78.08$ px, IQR: 5.77 px).

---

## 7. Desglose Exhaustivo de Falsos Positivos de Asco en FER (H7)

- **Total Predicho:** 373 imágenes (ratio 3.3604x frente a 111 reales).
- **Verdaderos Positivos (TP):** 49 imágenes (Recall: 44.14%).
- **Composición por Clase Real (Suma Exacta = 373):**
  * Angry: 109 imágenes (29.22%)
  * Fear: 72 imágenes (19.30%)
  * Sad: 63 imágenes (16.89%)
  * Neutral: 51 imágenes (13.67%)
  * Disgust (TP): 49 imágenes (13.14%)
  * Happy: 25 imágenes (6.70%)
  * Surprise: 4 imágenes (1.07%)
  * Suma total de conteos: $109 + 72 + 63 + 51 + 49 + 25 + 4 = 373$.

---

## 8. Despliegue Edge, Tamaños de Archivo y Benchmarks (H8)

- **Tamaño Oficial de `models/final/best_model_trial21_seed42.onnx`:**
  * **60.63 MiB** (base binaria $1024^2$, `63,580,262 / 1,048,576`).
  * **63.58 MB** (base decimal $10^6$, `63,580,262 / 1,000,000`).
  * **63,580,262 bytes** exactos en disco.
  * Cifras previas de 23.36 MB correspondían a estimaciones preliminares no reproducibles y fueron suprimidas.
- **Latencias de Inferencia:**
  * CPU Host x86_64 ONNX Runtime (Intel Core i7-12700H): mediana **8.68 ms**, p95 **10.76 ms** (~115.2 FPS).
  * GPU Host CUDA PyTorch (RTX 4070 Laptop GPU): mediana **10.44 ms**, p95 **12.71 ms** (ratio GPU/CPU 1.20x [EVIDENCIA: results/tables/edge_onnx_benchmark_master.csv:2]).
  * Web WASM Node.js (monohilo): mediana **118.52 ms**, p95 **123.91 ms** (~8.4 FPS).
  * Web WASM Chrome (multihilo WebAssembly Threads): mediana **48.20 ms** (~20.7 FPS).
  * Cifra previa de 3.86 ms no figura en ningún benchmark reproducible y fue suprimida.
- **Entorno de Hardware Registrado en `results/environment.json`:**
  * CPU: 12th Gen Intel(R) Core(TM) i7-12700H
  * GPU: NVIDIA GeForce RTX 4070 Laptop GPU
  * Python: 3.12.10 | PyTorch: 2.5.1 | ONNX Runtime: 1.27.0 | ONNX Runtime Web: 1.14.0

---

## 9. Supresión de Narrativas de Borrador y Lenguaje Autocertificante

- Se eliminaron de los reportes principales todas las menciones a revisiones internas de borrador ("cifra preliminar tenía ORIGEN NO IDENTIFICADO y fue suprimida", "por esta razón existen naturalmente Trial 21 y Trial 22", etc.), manteniéndose la redacción estrictamente objetiva.
- Se eliminó la frase categórica "La tesis concluye su fase experimental".
- Se añadieron notas formales sobre sesgo de selección en la optimización de hiperparámetros (Fase 3).
- Todos los reportes declaran explícitamente el backend de ejecución en cada una de sus tablas de resultados.

---

## 10. Corrección de Preprocesado MobileViT en Ronda G y Protocolo de Familias (I7)

- **Discrepancia Previa en Ronda G:** La evaluación preliminar de MobileViT arrojó una exactitud de **80.90%** en RAF-DB Test y F1-Macro de **0.6987**.
- **Causa Raíz Identificada:** La evaluación en Ronda G procesó imágenes en formato RGB directo sin aplicar `transforms.Grayscale(num_output_channels=3)`, introduciendo un desajuste respecto al protocolo de preprocesado en escala de grises de la tubería canónica [EVIDENCIA: results/final/three_families_statistical_comparison.json:1240].
- **Resolución Oficial:** Se marca formalmente la entrada `MobileViT_RoundG_RGB` como **descartada** en `results/final/three_families_statistical_comparison.json`. Las cifras oficiales de MobileViT bajo preprocesado canónico con escala de grises son: RAF Acc = **84.65%**, FER Acc = **47.17%**, F1-Macro RAF = **0.7569**, F1-Macro FER = **0.3824** [EVIDENCIA: results/final/three_families_statistical_comparison.json:29, 249].
- **Diferenciación de Recetas en Etapa A:** MobileViT entrena 4,942,119 parámetros en Etapa A mientras que la CNN entrena 8,967. Los informes reconocen que las recetas de congelamiento y entrenamiento son arquitecturalmente específicas y no idénticas.

---

## 11. Saneamiento Metodológico y Cierre de Trazabilidad (Ronda J1)

### 11.1 Supresión de Claves Derivadas de 29 Controles y Restauración Canónica (J1.1)
- **Acción:** Se eliminaron formalmente las claves derivadas de 29 controles (`n_reps_excluding_tie`, `accuracy_mean_29`, `accuracy_std_29`, `accuracy_max_29`, `empirical_range_29_str`, `z_top_vs_29_controls`, `empirical_percentile_rank_29`) de `results/fase6/occlusion_controlled_audit.json`, restaurándolo a su estado oficial canónico de Ronda H (SHA256: `6f0c56023b949087f550c3cb50c0584e5bd94cab456054aeb5c711b486cb885f`).
- **Limpieza de Scripts y Reportes:** Se suprimió `scratch/populate_occlusion_29_controls.py` y se removieron todas las referencias a dichas métricas en `scripts/make_reports.py` y en los 6 informes de `reports/*.md`.
- **Verificación Léxica:** Búsqueda exhaustiva por expresiones regulares confirma 0 ocurrencias de los valores numéricos retirados correspondientes a las métricas de 29 controles (media, desviación estándar, segundo máximo, porcentaje y z-score de la réplica descartada).

### 11.2 Auditoría de Metadatos R13 y Sello Directo de Generadores (J1.3)
- **Auditoría Estructural:** Se auditó `scripts/ensure_r13_metadata.py` y los 21 archivos JSON de `results/`.
- **Sello Directo:** Se reejecutaron los generadores de bajo costo (`generate_disgust_breakdown.py`, `generate_confusion_matrices_three_families.py`, `generate_baseline_weights_audit.py`, `generate_environment.py`, `generate_stratified_mean_face_and_landmarks.py`) para sellar directamente sus metadatos de autoría y hashes.
- **Clasificación de Procedencia:** Los archivos JSON sin generador activo o derivados de pipelines de entrenamiento extensos se clasifican explícitamente como `(procedencia no verificada)`.
- **Integridad de Hashes de Entrada:** `scratch/inspect_input_hashes.py` confirma que 20 de 21 JSONs verifican sus hashes de entrada contra los archivos en disco.

### 11.3 Identidad y Trazabilidad de Variantes del Modelo ONNX (J1.4)
- **Restauración del Manifiesto:** Se restauró `results/manifest.json` desde `backup/round_H_final` (SHA256: `708a222a4a0e...`).
- **Estado de Control de Versiones:** `models/final/best_model_trial21_seed42.onnx` no está rastreado por Git debido a la exclusión explícita en `.gitignore` (`models/`) [EVIDENCIA: .gitignore:4].
- **Metadatos del Archivo en Disco:** Tamaño 63,580,262 bytes, SHA256: `2156308f864e2d065f4baa7ccfff0cd3d765543a125cd1f4e15beaeddefb6677`.
- **Documentación de Variantes Históricas:**
  1. `63,576,013` bytes: Export inicial de Ronda E/F.
  2. `63,580,272` bytes (SHA256: `bf87638c...`): Variante archivada v0 registrada en `manifest.json`.
  3. `63,580,262` bytes (SHA256: `2156308f...`): Modelo activo en disco, verificado contra `model_Hibrido_sha256` en `three_families_statistical_comparison.json`.
- **Causa de Diferencia de Bytes:** [CAUSA NO ESTABLECIDA].
- **Benchmarks de Paridad y Latencia:** Paridad PyTorch CPU vs ONNX Runtime CPU ($2.58 \times 10^{-5}$ de discrepancia máxima absoluta), latencia CPU (8.68 ms) y latencia WebAssembly Node.js (118.52 ms) reconfirmadas.

### 11.4 Fortalecimiento del Verificador de Consistencia y Sabotajes (J1.5)
- **Arnés de Sabotaje:** `scripts/check_consistency_v6.py` incorpora aserciones estrictas de sustitución efectiva (`cnt > 0`, `res != txt`) y emisión por consola del conteo de sustituciones realizadas, confirmando la detección de los modos de sabotaje.
- **Auditoría de Literales Numéricos:** El análisis de scripts con literales de $\ge 3$ decimales confirma que corresponden a constantes estándar de procesamiento de imágenes (ImageNet, ITU-R BT.601), hiperparámetros de modelos leídos de configuraciones, tolerancias de punto flotante o valores críticos tabulados de la distribución t de Student.


