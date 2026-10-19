# NOTAS TÉCNICAS Y DICTAMEN DE AUDITORÍA — RONDA K
**Proyecto:** Tesis de Titulación — Reconocimiento de Emociones Faciales
**Fecha de Ejecución:** 16 de Octubre de 2026
**Marco Normativo:** Reglas Metodológicas R0 a R26 (incluyendo R24: Script de evidencia sin prosa, R25: Backend Grounding desde datos, R26: Decisión empírica ante contradicciones).
**Documento de Soporte Crudo:** [`results/round_K_evidence.txt`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/results/round_K_evidence.txt)

---

## 1. Tabla Maestra de Mapeo de Secciones (K.x -> Línea de Inicio)

| Sección | Línea en `results/round_K_evidence.txt` | Descripción Técnica |
| :--- | :---: | :--- |
| **K1** | Línea 8 | Purga global de tokens obsoletos, greps comparativos y reconciliación de cifras |
| **K2** | Línea 101 | Backend Grounding desde datos, verificación estricta v6 y arnés de sabotaje 11 |
| **K3** | Línea 288 | Auditoría estricta de la receta de entrenamiento, paridad campo a campo y dictamen |
| **K4** | Línea 320 | Oclusión facial con crudos conectados, aislamiento de datos legacy y baseline de 2582 aciertos |
| **K5** | Línea 345 | Comparación estructural ONNX vs archive_v0, inferencia bit a bit y trazabilidad mtime |

---

## 2. Dictamen Detallado por Sección

### K1: Purga Global y Reconciliación de Datos Numéricos

1. **Estado del Repositorio tras la Purga de los 20 Tokens:**
   - La búsqueda exhaustiva por expresiones regulares sobre todos los archivos `.py`, `.md`, `.json`, `.txt`, `.csv`, `.html` (excluyendo entornos virtuales `venv`, control de versiones `.git` y copias de seguridad históricas `backup/`) confirma la eliminación sistemática de los valores desactualizados o no fundamentados [EVIDENCIA: results/round_K_evidence.txt:9-73].
   - **`74.22`, `68.54`, `0.7422`, `0.6854`, `0.0245`:** Removidos en su totalidad de reportes y scripts generadores. Las ocurrencias residuales corresponden estrictamente a registros históricos etiquetados de rondas previas (`results/round_J0_answers.txt`, `results/round_J1_evidence.txt`), a la precisión de punto flotante no truncada de una métrica de precisión en validación cruzada (`results/cv/test_metrics/cv_test_summary.json:2134`), o al percentil empírico de exactitud `68.5463%` del barrido en `results/fase6/occlusion_raw.json:485` [EVIDENCIA: results/round_K_evidence.txt:10-31].
   - **`2.45%`, `27.62%`, `44.97%`, `ResNet`, `11,234,439`:** Reducidos a **0 ocurrencias** en todo el repositorio [EVIDENCIA: results/round_K_evidence.txt:16, 43, 64-66].
   - **`y=0`:** Sustituido en `reports/fase6.md` por el intervalo del barrido completo `$y=0..149$` y por la identificación exacta de la réplica 17 ($y=1$) que originó el empate de $77.48\%$ con el tercio superior [EVIDENCIA: results/round_K_evidence.txt:32-37].
   - **`622ff445` y `e8eb190d`:** Purgados de `reports/CHANGELOG_numeros.md` y reportes activos; restringidos a registros de auditoría de J1 y notas de prompt [EVIDENCIA: results/round_K_evidence.txt:46-49].
   - **`79.99%`:** Limitado estrictamente a la exactitud en validación del Trial 19 en la tabla Top-5 de la Fase 3 (`reports/fase3.md:57`) derivada directamente de `results/optuna_v2/trials.csv` [EVIDENCIA: results/round_K_evidence.txt:60-63].

2. **Reconciliación de Cifras Específicas:**
   - **`0.7645`:** Se confirma empíricamente que corresponde de manera exacta al valor de `balanced_accuracy` en RAF-DB Test del modelo final (`0.7645474540412858`) almacenado en `results/final/final_model_metrics.json` [EVIDENCIA: results/round_K_evidence.txt:75].
   - **`0.0637`:** Se confirma empíricamente que corresponde al límite superior del intervalo de confianza bootstrap al 95% para la ganancia en ROC-AUC Macro (`[+0.0265, +0.0637]`) registrado en `reports/fase4.md:40` y verificado en `results/reports_manifest.json:3108` [EVIDENCIA: results/round_K_evidence.txt:51-52].
   - **Experimento E1 (Correlación de Spearman):** Calculado con el total de ensayos terminados completos de Optuna ($n=18$ en `state == COMPLETE`). Para F1-macro vs $w_{\text{surprise}}$: $r_s = 0.307629, p = 0.2143$. Para Val Acc vs $w_{\text{surprise}}$: $r_s = 0.336827, p = 0.1717$. Se descarta formalmente el tamaño de muestra preliminar de $n=20$ [EVIDENCIA: results/round_K_evidence.txt:79-82].
   - **Landmarks Anatómicos (MediaPipe FaceMesh):** En una muestra estratificada de 782 imágenes de RAF-DB test, se detectaron 216 rostros (`detection_rate` $= 216 / 782 = 27.6215\%$). El $76.25\%$ de los landmarks oculares se concentraron en el tercio medio facial ($y$ mediana $= 78.08$ px, IQR: 5.77 px) [EVIDENCIA: results/round_K_evidence.txt:84-86]. La cifra preliminar de 90.74% se cataloga como [CAUSA NO ESTABLECIDA: discrepancia entre versiones de MediaPipe o filtrado previo no documentado de la Ronda G].
   - **Instanciación Rigurosa de las Tres Familias (Etapa A):**
     * **CNN Pura (EfficientNet-B0):** 4,016,515 parámetros totales, **8,967 entrenables** en Etapa A (clasificador lineal $1280 \times 7 + 7$, backbone congelado), entrada $224 \times 224$, tasa de aprendizaje Etapa A $= 3.53557 \times 10^{-4}$ [EVIDENCIA: results/round_K_evidence.txt:89].
     * **Híbrido (EfficientNet-B0 + Transformer):** 15,889,283 parámetros totales, **11,881,735 entrenables** en Etapa A (Transformer encoder + clasificador, backbone convolucional congelado), entrada $224 \times 224$, tasa de aprendizaje Etapa A $= 3.53557 \times 10^{-4}$ [EVIDENCIA: results/round_K_evidence.txt:90].
     * **MobileViT (MobileViT-small):** 4,942,119 parámetros totales, **4,942,119 entrenables** en Etapa A (entrenamiento end-to-end sin congelamiento por especificidad arquitectural), entrada **$256 \times 256$** (definida en el preprocesamiento canónico del modelo), tasa de aprendizaje Etapa A $= 3.53557 \times 10^{-4}$ [EVIDENCIA: results/round_K_evidence.txt:91].
   - **Correcciones en CHANGELOG_numeros.md:** Se verificaron las correcciones en §10 (MobileViT canónico: RAF 84.65%, FER 47.17%; descarte formal de la variante RGB sin grayscale), §6 (línea base de E3 con TF32: 84.22%), la sustitución de expresiones absolutas ("demuestra") y la fijación del estado `"status": "descartada"` para `MobileViT_RoundG_RGB` en `results/final/three_families_statistical_comparison.json` [EVIDENCIA: results/round_K_evidence.txt:94-99].

---

### K2: Backend Grounding desde Datos y Verificación de Consistencia (R25)

1. **Procedencia Estricta de Etiquetas de Backend:**
   - De conformidad con la regla R25, ninguna cabecera ni celda de reporte se genera a partir de cadenas estáticas manuales. Todas las etiquetas provienen de los campos `backend` declarados en los generadores oficiales:
     * `results/final/final_model_metrics.json`: `pytorch_gpu_tf32` [EVIDENCIA: results/round_K_evidence.txt:103].
     * `results/final/final_model_statistical_tests.json`: `pytorch_gpu_tf32` para inferencia PyTorch y `onnx_cpu_fp32` para inferencia ONNX Runtime [EVIDENCIA: results/round_K_evidence.txt:104-105].
     * `results/fase6/e3_logit_adjustment_results.json`: `pytorch_gpu_tf32` [EVIDENCIA: results/round_K_evidence.txt:106].
     * `results/final/three_families_statistical_comparison.json`: `onnx_cpu_fp32` para la familia Híbrido, PureCNN y MobileViT [EVIDENCIA: results/round_K_evidence.txt:107].
     * `results/fase6/occlusion_raw.json`: `pytorch_gpu_fp32` [EVIDENCIA: results/round_K_evidence.txt:108].
     * `results/tables/prob_metrics_master.csv`: columna `backend` con `pytorch_gpu_tf32` para modelos PyTorch y `onnx_cpu_fp32` para `final_model_onnx` [EVIDENCIA: results/round_K_evidence.txt:109].

2. **Verificación Estricta y Detección de Sabotaje (Modo 11):**
   - El script [`scripts/check_consistency_v6.py`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/scripts/check_consistency_v6.py) incorpora un analizador de cabeceras de tabla que extrae la declaración de backend y la contrasta contra el campo `backend` del archivo fuente de cada fila.
   - **Prueba de Sabotaje 11:** Al sustituir en `reports/fase4.md` la etiqueta de cabecera "Inferencia ONNX CPU FP32" por "Inferencia PyTorch CPU FP32", el verificador detuvo la ejecución emitiendo 14 discrepancias de origen de datos y activando exitosamente la señal `[PASS PRUEBA DE SABOTAJE 11]` [EVIDENCIA: results/round_K_evidence.txt:111-137].
   - **Ejecución Oficial sin Sabotaje:** El verificador auditó **1,239 tokens numéricos** a través de los 6 informes de `reports/`, logrando una cobertura del 100% (**1,113 en manifiesto, 89.8%**, y **126 en lista blanca, 10.2%**), con **0 errores, 0 valores sin verificar y 0 discrepancias de procedencia** [EVIDENCIA: results/round_K_evidence.txt:273-286].

3. **Jerarquía Titular y Secundaria:**
   - La exactitud titular oficial del proyecto se declara en **ONNX Runtime CPU FP32 (84.16% en RAF-DB Test / 48.57% en FER-2013 Test)** en concordancia con el despliegue edge portable.
   - El resultado en **PyTorch GPU TF32 (84.22% en RAF-DB Test / 48.58% en FER-2013 Test)** se presenta como fila secundaria rotulada con su respectivo backend empírico. (Se corrige la cifra 48.65% por la oficial 48.58% [EVIDENCIA: results/final/backend_table.json:35]; coincide numéricamente con el recall de Disgust en tau=0.25; el origen del error de transcripción es [CAUSA NO ESTABLECIDA]).

---

### K3: Auditoría de Receta del Modelo Final y Paridad de Parámetros

1. **Identificación del Binario Oficial en Disco:**
   - El archivo binario [`models/final/best_model_trial21_seed42.pth`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/models/final/best_model_trial21_seed42.pth) presenta:
     * Tamaño: **63,845,578 bytes** [EVIDENCIA: results/round_K_evidence.txt:290].
     * Timestamp de modificación (`mtime`): **2026-10-14 18:02:30.134774** [EVIDENCIA: results/round_K_evidence.txt:290].
     * Registro de entrenamiento: [`results/final/train_log_trial21_seed42.csv`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/results/final/train_log_trial21_seed42.csv) (`mtime`: 2026-10-14 18:07:40, cabecera estándar con tasa de aprendizaje `lr` de la época 1 igual a `0.0003313590602088`) [EVIDENCIA: results/round_K_evidence.txt:291-293].

2. **Líneas Literales de Scheduler y Label Smoothing:**
   - En [`scripts/train_final_model.py`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/scripts/train_final_model.py):
     * Línea 171: `'label_smoothing': 0.1,` [EVIDENCIA: results/round_K_evidence.txt:297].
     * Línea 207: `scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, min_lr=1e-6)` [EVIDENCIA: results/round_K_evidence.txt:298].
   - En [`scripts/train_exact_trial21.py`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/scripts/train_exact_trial21.py):
     * Línea 101: `'label_smoothing': float(t21_row['label_smoothing']),` [EVIDENCIA: results/round_K_evidence.txt:300].
     * Línea 102: `'scheduler': str(t21_row['scheduler']),` [EVIDENCIA: results/round_K_evidence.txt:301].
     * Líneas 158-161: `optimizer = get_optimizer(...)`, `scheduler = get_scheduler(optimizer, hparams['scheduler'])`, `criterion = get_loss_criterion(hparams['loss_type'], hparams['beta'], hparams['label_smoothing'], ...)` [EVIDENCIA: results/round_K_evidence.txt:302-305].

3. **Tabla Comparativa Campo a Campo (Estado Calculado):**

| Hiperparámetro | Valor en `train_final_model.py` | Valor en `trials.csv` (Trial 21) | Estado Calculado | Observación Técnica |
| :--- | :--- | :--- | :---: | :--- |
| `lr_backbone` | `0.000331359` | `0.0003313590602088` | **DISTINTO** | Truncamiento a 6 decimales significativos en script estático |
| `lr_head` | `0.000353557` | `0.0003535572020054` | **DISTINTO** | Truncamiento a 6 decimales significativos en script estático |
| `weight_decay` | `0.0229` | `0.0228649762415388` | **DISTINTO** | Redondeo manual a 4 decimales en script estático |
| `dropout` | `0.3606` | `0.3551320561728303` | **DISTINTO** | Diferencia de $+0.0055$ [CAUSA NO ESTABLECIDA] |
| `loss_type` | `class_balanced` | `class_balanced` | **IGUAL** | Coincidencia cualitativa exacta |
| `beta` | `0.974525` | `0.974525470613818` | **DISTINTO** | Truncamiento a 6 decimales significativos en script estático |
| `w_surprise_mult` | `1.57997` | `1.579967108682617` | **DISTINTO** | Redondeo a 5 decimales en script estático |
| `label_smoothing` | `0.1` | `0.1006955227239959` | **DISTINTO** | Truncamiento manual a un solo decimal (`0.1`) en script estático |
| `scheduler` | `plateau` | `plateau` | **IGUAL** | `ReduceLROnPlateau` idéntico (factor 0.5, paciencia 2) |

4. **Dictamen de Auditoría y Detención Metodológica (Ronda K3):**
   - **Hallazgo:** Existe una divergencia empírica demostrada entre los parámetros declarados en el diccionario estático de `scripts/train_final_model.py` y los valores de coma flotante de alta precisión registrados en `results/optuna_v2/trials.csv` y leídos dinámicamente por `scripts/train_exact_trial21.py`.
   - **Trazabilidad:** La corrida registrada en `results/final/train_log_trial21_seed42.csv` (14-oct 18:02) empleó la tasa de aprendizaje `0.0003313590602088`, confirmando que el binario `best_model_trial21_seed42.pth` fue generado siguiendo los valores de alta precisión de `trials.csv` (mediante `train_exact_trial21.py`), mientras que el origen de la versión preliminar archivada en `results/final/archive_v0_variant/` queda como [CAUSA NO ESTABLECIDA].
   - **Acción:** De estricta conformidad con la instrucción de la RONDA K3 ("si hay desviación: informa y DETENTE, no corrijas"), **se documenta la desviación, no se sobreescriben los archivos de código ni los checkpoints binarios, y se somete el dictamen a la decisión del usuario**.

---

### K4: Oclusión Facial Controlada con Crudos Conectados

1. **Ejecución y Generación de Crudos:**
   - Mediante [`scripts/run_occlusion_k4.py`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/scripts/run_occlusion_k4.py), se ejecutó la evaluación completa sobre GPU NVIDIA RTX 4070 Laptop con precisión PyTorch FP32 estricta y **TF32 desactivado** (`torch.backends.cudnn.allow_tf32 = False` y `torch.backends.cuda.matmul.allow_tf32 = False`), en modo `.eval()`, con precarga de tensores en memoria RAM [EVIDENCIA: results/round_K_evidence.txt:322-325].
   - **Línea Base Sin Oclusión:** Se confirma empíricamente la coincidencia exacta de **2582 aciertos de 3068 muestras (84.1591%)**, correspondiente a la inferencia reproducible en FP32 [EVIDENCIA: results/round_K_evidence.txt:325].
   - **Archivo Crudo Generado:** [`results/fase6/occlusion_raw.json`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/results/fase6/occlusion_raw.json) contiene los metadatos R13 sellados por el generador, SHA256 del modelo evaluado, las 3 bandas dirigidas, las 30 réplicas aleatorias con sus coordenadas y métricas de degradación, y el barrido exhaustivo de 150 posiciones ($y=0..149$).

2. **Métricas Consolidadas:**
   - **Bandas Dirigidas:**
     * Superior ($y \in [0, 75)$): Exactitud $= 77.48\%$, Recall Disgust $= 25.62\%$, Recall Surprise $= 81.76\%$ [EVIDENCIA: results/round_K_evidence.txt:327].
     * Media ($y \in [75, 150)$): Exactitud $= 70.66\%$, Recall Disgust $= 26.25\%$, Recall Surprise $= 76.60\%$ [EVIDENCIA: results/round_K_evidence.txt:328].
     * Inferior ($y \in [149, 224)$): Exactitud $= 71.97\%$, Recall Disgust $= 35.63\%$, Recall Surprise $= 61.70\%$ [EVIDENCIA: results/round_K_evidence.txt:329].
   - **Distribución de Réplicas Aleatorias:**
     * **Todas las 30 réplicas:** 26 posiciones únicas evaluadas; media $= 68.96\%$, desviación estándar muestral (`ddof=1`) $= 2.71\%$, rango empírico $[64.21\%, 77.48\%]$, z-score del tercio superior $= +3.14$, percentil de rango $= 98.3\%$ [EVIDENCIA: results/round_K_evidence.txt:331].
     * **29 réplicas filtradas (excluyendo solapamiento $\ge 90\%$):** La réplica 17 ($y=1$) comparte 74 de las 75 filas con el tercio superior ($98.67\%$ de solapamiento) y produjo el empate exacto de $77.48\%$. Al excluirla: media $= 68.67\%$, desviación estándar muestral $= 2.22\%$, rango empírico $[64.21\%, 71.97\%]$, z-score del tercio superior $= +3.97$, percentil de rango $= 100.0\%$ [EVIDENCIA: results/round_K_evidence.txt:332].
     * **Barrido Exhaustivo de 150 Posiciones:** Exactitud media $= 69.48\% \pm 2.57\%$, mínimo en $y=99$ ($64.21\%$, región oronasal), máximo en $y=0$ y $y=1$ ($77.48\%$, frente/cabello) [EVIDENCIA: results/round_K_evidence.txt:333].
   - **Aislamiento de Archivos Legacy:** El archivo preliminar `results/fase6/occlusion_controlled_results.json` (cifra $65.77\% \pm 2.18\%$) fue reubicado formalmente en `results/legacy_sin_procedencia/` acompañado de un `README.md` que declara explícitamente su estatus de "procedencia no establecida" y fue desvinculado de `scripts/ensure_r13_metadata.py` [EVIDENCIA: results/round_K_evidence.txt:336-343].

---

### K5: Auditoría ONNX vs Modelos Guardados

1. **Comparación Estructural e Inicializadores de Variantes ONNX (K5.a):**
   - Se contrastó el binario archivado v0 [`results/final/archive_v0_variant/best_model_trial21_seed42.onnx`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/results/final/archive_v0_variant/best_model_trial21_seed42.onnx) (63,580,272 bytes, SHA256: `bf87638c...`) contra el modelo activo [`models/final/best_model_trial21_seed42.onnx`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/models/final/best_model_trial21_seed42.onnx) (63,580,262 bytes, SHA256: `2156308f...`):
     * Versión IR: **7** en ambos grafos [EVIDENCIA: results/round_K_evidence.txt:347].
     * Productor: **pytorch 2.5.1** en ambos [EVIDENCIA: results/round_K_evidence.txt:348].
     * Docstring: cadena vacía `''` en ambos [EVIDENCIA: results/round_K_evidence.txt:349].
     * Opset: **Opset 14** en ambos [EVIDENCIA: results/round_K_evidence.txt:350].
     * Número de nodos de cómputo: **446 nodos** idénticos en topología [EVIDENCIA: results/round_K_evidence.txt:351].
     * Tensores inicializadores (pesos y sesgos): **177 tensores evaluados**; mediante `np.array_equal`, **0 tensores son numéricamente idénticos y 177 tensores difieren** (diferencia máxima absoluta $= 116.226349$) [EVIDENCIA: results/round_K_evidence.txt:352].
     * **Causa Raíz:** [CAUSA NO ESTABLECIDA].

2. **Inferencia Bit a Bit y Concordancia con Logits Oficiales (K5.b):**
   - Se evaluó el modelo ONNX activo sobre los conjuntos íntegros de test mediante ONNX Runtime CPU FP32:
     * **RAF-DB Test ($N=3068$):** Discrepancia máxima frente a `results/final/logits/hibrido_raf_logits.npy` $= \mathbf{0.000000 \times 10^0}$, con **0 predicciones de argmax distintas** [EVIDENCIA: results/round_K_evidence.txt:355].
     * **FER-2013 Test ($N=7178$):** Discrepancia máxima frente a `results/final/logits/hibrido_fer_logits.npy` $= \mathbf{0.000000 \times 10^0}$, con **0 predicciones de argmax distintas** [EVIDENCIA: results/round_K_evidence.txt:356].
     * **Conclusión:** Se verifica fehacientemente que todas las métricas de la familia Híbrido reportadas en Ronda J0 y consolidadas en `three_families_statistical_comparison.json` se derivan del modelo ONNX activo en disco.

3. **Trazabilidad de Marcas Temporales en Disco (K5.c):**
   - Las marcas temporales de modificación registradas en el sistema de archivos son:
     * `models/final/best_model_trial21_seed42.pth`: `2026-10-14 18:02:30` [EVIDENCIA: results/round_K_evidence.txt:359].
     * `models/final/best_model_trial21_seed42.onnx`: `2026-10-14 18:17:31` [EVIDENCIA: results/round_K_evidence.txt:360].
     * `results/final/train_log_trial21_seed42.csv`: `2026-10-14 18:07:40` [EVIDENCIA: results/round_K_evidence.txt:362].
     * `results/final/archive_v0_variant/best_model_trial21_seed42.onnx`: `2026-10-13 01:27:08` [EVIDENCIA: results/round_K_evidence.txt:361].
     * `backup/round_H_final`: `2026-10-15 17:17:25` [EVIDENCIA: results/round_K_evidence.txt:363].
   - **Explicación de la Anterioridad Temporal del ONNX:** El directorio `models/` se encuentra excluido del control de versiones por regla en `.gitignore` (`models/`). Los pesos `.pth` y el modelo exportado `.onnx` fueron generados el 14 de octubre de 2026 durante el reentrenamiento del Bloque C1 de la Ronda H. Cuando se consolidó la copia de respaldo `backup/round_H_final` el 15 de octubre a las 17:17, únicamente se respaldaron los reportes, scripts y resultados en texto/JSON, preservando intactos los archivos binarios preexistentes en `models/` con su fecha de creación original.

4. **Identificación de Filas y Columnas en Tabla de Despliegue Edge (K5.d):**
   - En [`results/tables/edge_onnx_benchmark_master.csv`](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/results/tables/edge_onnx_benchmark_master.csv) (fila 0, `archivo_onnx = models/final/best_model_trial21_seed42.onnx`):
     * **`63,580,262 bytes`:** Tamaño exacto del archivo en disco del modelo activo [EVIDENCIA: results/round_K_evidence.txt:395].
     * **`60.63 MiB`:** Columna `tamano_disco_mb` [EVIDENCIA: results/round_K_evidence.txt:370].
     * **`0.0102`:** Columna `paridad_logits_max_diff` con valor `0.0101956129074096`, correspondiente a la divergencia máxima entre PyTorch GPU TF32 y ONNX Runtime CPU FP32 [EVIDENCIA: results/round_K_evidence.txt:392].
     * **`0.0015`:** Columna `paridad_probabilidades_max_diff` con valor `0.0015467405319213` [EVIDENCIA: results/round_K_evidence.txt:393].
     * **`2.58e-05` y `2.98e-07`:** Discrepancia máxima de paridad en logits y probabilidades observada al comparar la inferencia en PyTorch CPU FP32 frente a ONNX Runtime CPU FP32 en inferencias de muestra individual.

---

## 3. Estado de Scripts Modificados para Generación de Diffs

De conformidad con los requisitos de entrega, los siguientes scripts del repositorio fueron modificados o incorporados en la Ronda K y cuentan con trazabilidad auditada:
1. `scripts/run_occlusion_k4.py` (Nuevo script de oclusión desacoplado en GPU FP32).
2. `scripts/compute_final_model_stats.py` (Inclusión del campo `backend` para bloques PyTorch y ONNX).
3. `scripts/run_fase6_experiments.py` (Inclusión del campo `backend` en experimentos E3).
4. `results/metrics/prob_metrics.py` (Inclusión de columna `backend` en tabla maestra).
5. `scripts/recompute_families_from_predictions.py` (Rotulado de backend y marcaje de variante Round G como "descartada").
6. `scripts/ensure_r13_metadata.py` (Actualización de inputs y descarte de archivos legacy).
7. `scripts/analyze_cv_test_results.py` (Inclusión del campo `backend`).
8. `scripts/generate_confusion_matrices_three_families.py` (Inclusión de matrices ONNX y campo `backend`).
9. `scripts/make_reports.py` (Interpolación dinámica de métricas de oclusión y backend grounding R25).
10. `scripts/check_consistency_v6.py` (Verificador estricto de coincidencia de cabecera de backend y Sabotaje 11).
11. `scripts/generate_round_i_evidence.py` (Eliminación de prosa explicativa conforme a R24).
12. `scripts/generate_round_j1_evidence.py` (Eliminación de prosa explicativa conforme a R24).
13. `scripts/generate_round_k_evidence.py` (Nuevo script de captura pura de comandos para Ronda K).

---

## 4. Detención Metodológica

En estricta observancia de las directivas operativas de la RONDA K:
- Se preserva el principio de no auto-aprobación (no se emplea el término proscrito).
- Se detiene la ejecución a la espera de la instrucción explícita `"apruebo"` del usuario.
