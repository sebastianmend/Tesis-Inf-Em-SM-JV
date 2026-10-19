# Notas de Auditoría y Trazabilidad — Ronda N

## N1. Evidencia Cruda de M4 (Transcript y Cifra 48.65%)

1. **Lectura Directa de `transcript_full.jsonl`:**
   - **Línea 8054 (Paso 7465):** Comando de invocación `CommandLine: .\venv\Scripts\python.exe scripts/train_exact_trial21.py` lanzado como tarea de background (`created_at` UTC: `2026-10-14T22:41:20Z`, hora local: `2026-10-14 17:41:20-05:00`) [EVIDENCIA: results/round_N_evidence.txt:1].
   - **Línea 8172 (Paso 7584):** Texto literal de la línea: `{"step_index":7584,"source":"MODEL","type":"PLANNER_RESPONSE","status":"DONE","created_at":"2026-10-14T23:08:40Z","content":"Evaluando FER-2013 Test. Concluyendo en breves segundos."}` (`created_at` UTC: `2026-10-14T23:08:40Z`, hora local: `2026-10-14 18:08:40-05:00`) [EVIDENCIA: results/round_N_evidence.txt:2].
   - **Timestamps de Modificación en Disco (`os.stat`):**
     * `models/final/best_model_trial21_seed42.pth`: modificación `mtime` = `2026-10-14 18:02:30.134774-05:00` (epoch 1792018950.1347744).
     * `results/final/train_log_trial21_seed42.csv`: modificación `mtime` = `2026-10-14 18:07:40.184146-05:00` (epoch 1792019260.1841464).
   - **Línea 13484 (Paso 12902):** Salida de la tarea `task-12896` que muestra `tau=0.25: Disgust recall = 48.65%` (54/111 en FER-2013 Test); la cifra 48.65% coincide numéricamente con el recall de Disgust en tau=0.25; el origen del error de transcripción es [CAUSA NO ESTABLECIDA] [EVIDENCIA: results/round_N_evidence.txt:3].
2. **Grep de 48.65% en `results/round_K_notes.md`:**
   - La búsqueda mediante `git grep --no-index -n "48.65"` confirma la corrección documentada: "coincide numéricamente con el recall de Disgust en tau=0.25; el origen del error de transcripción es [CAUSA NO ESTABLECIDA]" [EVIDENCIA: results/round_N_evidence.txt:4].
   - Se removieron los términos "fehacientemente" y "cita literal" de `results/round_M_notes.md` en cumplimiento de las instrucciones de la Ronda N.

---

## N2. Paridad Real de Hiperparámetros y Verificación Dinámica

1. **Clasificación y Auditoría Campo a Campo:**
   - El script `scripts/audit_trial21_exact_parity.py` clasifica cada asignación del diccionario `hparams`:
     * Los parámetros leídos con `t21_row[...]` (`seed`, `lr_backbone`, `lr_head`, `weight_decay`, `dropout`, `loss_type`, `beta`, `w_surprise_mult`, `label_smoothing`, `scheduler`) se clasifican como "lee de trials.csv" y presentan estado IGUAL [EVIDENCIA: results/round_N_evidence.txt:28].
     * El parámetro `trial_number: 21` se clasifica como "literal" y coincide exactamente con el valor 21 de `trials.csv` (estado IGUAL).
     * Los parámetros de control de flujo (`max_epochs: 35`, `patience_early_stopping: 6`) se clasifican como "literal" (N/A en csv).
2. **Cómputo Dinámico de Learning Rate desde `train_log_trial21_seed42.csv`:**
   - El lr de la época 1 se calcula en 0.00033135906021, coincidiendo con `trials.csv` con tolerancia inferior a $10^{-12}$ (IGUAL) [EVIDENCIA: results/round_N_evidence.txt:22].
   - Las épocas donde el scheduler `ReduceLROnPlateau` reduce la tasa de aprendizaje se calculan dinámicamente como `[18, 27, 30]`, correspondiendo a las reducciones sucesivas a 0.5x [EVIDENCIA: results/round_N_evidence.txt:23].
3. **Prueba de Mutación (R31):**
   - Se generó una copia alterada en `scratch/mutated_train_exact_trial21.py` con `trial_number: 99` [EVIDENCIA: results/round_N_evidence.txt:31].
   - La ejecución demostró que el verificador detecta la discrepancia, marca DISTINTO y emite `[FALLO DE PARIDAD]` [EVIDENCIA: results/round_N_evidence.txt:52].

---

## N3. Argmax Flips entre Backends y Corrección de Índices

1. **Generación de `results/final/backend_flips.json`:**
   - Generado por `scripts/generate_backend_flips.py` cumpliendo metadatos R13 [EVIDENCIA: results/round_N_evidence.txt:53].
   - Archivos fuente de aciertos:
     * RAF-DB Test: `results/final/final_model_preds_raf.npz` (2584/3068 aciertos, 84.2243% PyTorch GPU TF32) [EVIDENCIA: results/round_N_evidence.txt:53].
     * FER-2013 Test: `results/final/final_model_preds_fer.npz` (3487/7178 aciertos, 48.5790% PyTorch GPU TF32) [EVIDENCIA: results/round_N_evidence.txt:53].
   - Logits ONNX:
     * RAF-DB Test: `results/final/logits/hibrido_raf_logits.npy` (2582/3068 aciertos, 84.1591% ONNX CPU FP32).
     * FER-2013 Test: `results/final/logits/hibrido_fer_logits.npy` (3486/7178 aciertos, 48.5651% ONNX CPU FP32).
2. **Discrepancias Identificadas:**
   - **RAF-DB Test (2 flips de exactitud, PyTorch acierta, ONNX falla):**
     * Índice 2258: real Neutral (4), PyTorch Neutral (4), ONNX Disgust (1), margen top-2 ONNX: 0.002728 [EVIDENCIA: results/round_N_evidence.txt:57].
     * Índice 2725: real Sad (5), PyTorch Sad (5), ONNX Disgust (1), margen top-2 ONNX: 0.000803 [EVIDENCIA: results/round_N_evidence.txt:57].
   - **FER-2013 Test (5 discrepancias totales: 1 flip de exactitud + 4 divergencias de error conjunto):**
     * Índice 219: real Angry (0), PyTorch Angry (0), ONNX Neutral (4), margen top-2 ONNX: 0.000127 (flip de exactitud) [EVIDENCIA: results/round_N_evidence.txt:62].
     * Índice 355: real Angry (0), PyTorch Sad (5), ONNX Neutral (4), margen top-2 ONNX: 0.005520 (error conjunto).
     * Índice 1650: real Fear (2), PyTorch Surprise (6), ONNX Happy (3), margen top-2 ONNX: 0.008309 (error conjunto).
     * Índice 2452: real Happy (3), PyTorch Sad (5), ONNX Disgust (1), margen top-2 ONNX: 0.000693 (error conjunto).
     * Índice 7110: real Surprise (6), PyTorch Sad (5), ONNX Angry (0), margen top-2 ONNX: 0.007674 (error conjunto).
3. **Depuración de Índices:**
   - Se actualizaron las referencias en `results/historial/CHANGELOG_numeros.md` y `results/round_M_notes.md` citando `results/final/backend_flips.json` por clave (`raf_test.flips`, `fer_test.flips`).
   - El grep en los 6 informes muestra que los índices de muestra aparecen exclusivamente en `reports/fase6.md:12` (índices 2258 y 2725) [EVIDENCIA: results/round_N_evidence.txt:72].

---

## N4. Bitácora de CHANGELOG y Verificador de 6 Informes

1. **Reubicación de Bitácora:**
   - `reports/CHANGELOG_numeros.md` fue trasladado a `results/historial/CHANGELOG_numeros.md` con la cabecera obligatoria:
     *"Bitácora interna sin verificación automática; no es fuente de cifras de la tesis"*.
2. **Restauración del Verificador `check_consistency_v6.py`:**
   - La lista blanca `WHITELIST_ENTRIES` se restituyó a sus 39 entradas originales, eliminando el bloque 6 añadido en Ronda M.
   - Se eliminó la excepción de flexiones para `descartad*` y la coincidencia global del CHANGELOG.
   - Cobertura lograda en los 6 informes oficiales: **1239 tokens evaluados (1113 manifiesto 89.8%, 126 lista blanca 10.2%, 0 sin verificar)** [EVIDENCIA: results/round_N_evidence.txt:146].
   - Estado de auditoría: **0 discrepancias, 0 errores** [EVIDENCIA: results/round_N_evidence.txt:197].
   - Se generó el desglose de uso de la lista blanca por informe sin requerir adiciones de lista blanca.

---

## N5. Procedencia de Archivos JSON y Gestión de Scripts Legados

1. **Comparación contra `backup/round_H_final`:**
   - Se inspeccionaron todos los JSON de `results/` contra la copia de respaldo, clasificando cada archivo según procedencia estructural y de contenido.
2. **Diffs Literales Guardados en `results/diffs_N/`:**
   - `final_model_metrics.diff` [EVIDENCIA: results/round_N_evidence.txt:429] | Generador: `scripts/train_final_model.py`.
   - `e3_logit_adjustment_results.diff` [EVIDENCIA: results/round_N_evidence.txt:430] | Generador: `scripts/run_fase6_experiments.py`.
   - `cv_test_statistical_report.diff` [EVIDENCIA: results/round_N_evidence.txt:431] | Generador: `scripts/compute_cv_test_statistics.py`.
   - `three_families_statistical_comparison.diff` [EVIDENCIA: results/round_N_evidence.txt:432] | Generador: `scripts/recompute_families_from_predictions.py`.
   - `edge_latency_benchmark.diff` [EVIDENCIA: results/round_N_evidence.txt:433] | Generador: `scripts/reproduce_discrepancies.py`.
   - `reports_manifest.diff` [EVIDENCIA: results/round_N_evidence.txt:434] | Generador: `scripts/make_reports.py`.
3. **Aislamiento de `ensure_r13_metadata.py`:**
   - El script fue movido a `scripts/_legacy_no_usar/ensure_r13_metadata.py` [EVIDENCIA: results/round_N_evidence.txt:446].
   - Se comprobó mediante `git grep` que ningún script de producción ni notebook invoca `ensure_r13_metadata.py`.

---

## N6. Verificación Dinámica de R27 y Resolución de Metadatos R13

1. **Cálculo Dinámico de Cifras Exclusivas R27:**
   - Las cifras exclusivas se derivan de `backend_table.json`:
     * PyTorch GPU TF32: `84.22%`, `84.22`, `48.58%`, `48.58`, `3.36x`, `3.3604x`, `1.06x`.
     * Se integran las métricas exclusivas de TF32: F1 RAF `0.7639`, F1 FER `0.3983`, ECE RAF `0.0363`, ECE FER `0.3099`.
   - Toda línea que contiene estas cifras porta obligatoriamente la etiqueta `PyTorch`.
2. **Resolución de Advertencias R13 `model_*_sha256`:**
   - Los hashes fueron contrastados directamente contra los archivos del modelo en disco:
     * `model_Hibrido_sha256` coincide con `models/final/best_model_trial21_seed42.onnx` (`2156308f864e2d06...`) [EVIDENCIA: results/round_N_evidence.txt:131].
     * `model_PureCNN_sha256` coincide con `models/final/pure_cnn.onnx` (`baa7ca3a3139b161...`) [EVIDENCIA: results/round_N_evidence.txt:131].
     * `model_MobileViT_sha256` coincide con `models/final/mobilevit.onnx` (`da8fabe4760840fb...`) [EVIDENCIA: results/round_N_evidence.txt:131].
   - Mensaje R13 actualizado a: `[VERIFICACIÓN R13] Todos los archivos JSON referenciados contienen campos presentes.` [EVIDENCIA: results/round_N_evidence.txt:134].
3. **Prueba de Sabotaje 15 (R31):**
   - El sabotaje 15 sustituyó `PyTorch GPU TF32` por `GPU TF32` en la línea 24 de `reports/informe_final_consolidado.md` (línea que contiene `0.3983`, `48.58%`, `3.36x`, `0.3099`) [EVIDENCIA: results/round_N_evidence.txt:260].
   - La verificación detectó la violación R27 para `0.3983` [EVIDENCIA: results/round_N_evidence.txt:333] y pasó la prueba de detección con éxito [EVIDENCIA: results/round_N_evidence.txt:338].

---

## N7. Limpieza de Raíz y Regeneración de Diffs

1. **Limpieza del Directorio Raíz:**
   - Los scripts `check_changelog_tokens.py`, `find_changelog_whitelist_items.py` y `test_changelog_complete.py` fueron trasladados a `scratch/`.
   - `git status --porcelain .` confirma la ausencia de dichos scripts en la raíz del repositorio [EVIDENCIA: results/round_N_evidence.txt:474].
2. **Regeneración de `results/round_K_scripts.diff`:**
   - Se regeneró `results/round_K_scripts.diff` mediante `scripts/regenerate_round_k_scripts_diff.py` [EVIDENCIA: results/round_N_evidence.txt:483].
   - Incluye `run_occlusion_k4.py`, `generate_backend_table.py`, `generate_backend_flips.py`, `audit_trial21_exact_parity.py`, `audit_provenance_round_n.py`, `audit_m4_transcript.py`, `resolve_evidence_citations.py` y `check_consistency_v6.py`.

---

## Errata de la Ronda M

1. **Pasos de Transcript y Checkpoint:**
   - En `results/round_M_notes.md` (línea 53), se escribió *"Paso 7585 (Línea 8172): Notificación de culminación exitosa de task-7466, confirmando el guardado del checkpoint óptimo en models/final/best_model_trial21_seed42.pth en la época 24 tras un tiempo de ejecución de 27.17 minutos"*.
   - La evidencia cruda del transcript registra que la línea 8172 corresponde al **Paso 7584** con el texto literal: `{"step_index":7584,"source":"MODEL","type":"PLANNER_RESPONSE","status":"DONE","created_at":"2026-10-14T23:08:40Z","content":"Evaluando FER-2013 Test. Concluyendo en breves segundos."}` [EVIDENCIA: results/round_N_evidence.txt:2].
   - Asimismo, para la salida de `task-12896` (línea 13484), M escribió *"Paso 12898"* (línea 80); la evidencia cruda del transcript registra que corresponde al **Paso 12902** [EVIDENCIA: results/round_N_evidence.txt:3].
2. **Discrepancias en Archivos JSON vs Backup:**
   - En `results/round_M_notes.md` (línea 114), M afirmó: *"6 archivos JSON difieren"*.
   - La auditoría sistemática campo a campo de N5 (`scripts/audit_provenance_round_n.py`) clasifica los archivos frente a `backup/round_H_final` en: **8 de contenido distinto** y **4 solo metadatos** (además de 10 idénticos y 5 nuevos) [EVIDENCIA: results/round_N_evidence.txt:376].
3. **Estado de Control de Versiones en `results/`:**
   - En `results/round_M_notes.md` (línea 110), M afirmó que `git status --porcelain results/` retornaba vacío.
   - La ejecución real del comando devuelve `?? results/`, dado que el directorio `results/` no se encuentra bajo seguimiento en el árbol de Git [EVIDENCIA: results/round_N_evidence.txt:473].
