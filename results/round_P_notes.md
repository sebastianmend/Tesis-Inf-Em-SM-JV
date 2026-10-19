# Notas de la Ronda P (Micro-ronda Final — Documentación)

## P1. Corrección y Desglose de Lista Blanca (Reglas R20 y R32)

1. **Lectura directa por script de la línea impresa en Ronda O:**
   - En la evidencia de la Ronda O, la línea 311 imprime literalmente: `"Total de tokens permitidos fuera de celdas de tabla: 37"` [EVIDENCIA: results/round_P_evidence.txt:2].
   - La cita en las notas previas que indicaba 32 entradas correspondía a un conteo preliminar manual desactualizado.
2. **Cálculo automatizado de entradas y tokens únicos:**
   - **Total de entradas registradas en `WHITELIST_ENTRIES`:** **37** [EVIDENCIA: results/round_P_evidence.txt:3].
   - **Total de tokens ÚNICOS en `WHITELIST`:** **34** [EVIDENCIA: results/round_P_evidence.txt:4].
   - **Diferencia de 3 tokens repetidos:**
     * Token `'1'` aparece 2 veces [EVIDENCIA: results/round_P_evidence.txt:5] (sección de primer nivel §1 y semilla determinista secundaria para réplica de ruido).
     * Token `'2'` aparece 2 veces [EVIDENCIA: results/round_P_evidence.txt:6] (sección de primer nivel §2 y semilla determinista terciaria para réplica de ruido).
     * Token `'4'` aparece 2 veces [EVIDENCIA: results/round_P_evidence.txt:7] (sección de primer nivel §4 y grados de libertad K-1=4 en validación cruzada).
3. **Registro en notas:**
   - Se añadió la sección *"Errata P1"* al final de `results/round_O_notes.md` sin alterar el cuerpo del texto original.

---

## P2. Errata en Fila `edge_latency_benchmark.json` (Tabla de Procedencia)

1. **Corrección de contradicción textual:**
   - En la sección O3.1 de `round_O_notes.md`, la frase *"a pesar de ser generado por train_final_model.py"* contradecía la columna correspondiente de la tabla de procedencia.
2. **Texto literal extraído de la tabla por script:**
   - `results/final/edge_latency_benchmark.json | scripts/reproduce_discrepancies.py | scripts/reproduce_discrepancies.py | caería en else por defecto ('scripts/reproduce_discrepancies.py') | sello retroactivo posible` [EVIDENCIA: results/round_P_evidence.txt:10].
   - Tanto la regla por defecto en `scripts/_legacy_no_usar/ensure_r13_metadata.py` como el metadato del archivo consignan `scripts/reproduce_discrepancies.py`.
3. **Registro en notas:**
   - Se incorporó *"Errata P2"* al final de `results/round_O_notes.md`.

---

## P3. Lenguaje Descriptivo Neutral y Evidencia de Transcript (R6, R28)

1. **Sustitución de términos valorativos:**
   - Se eliminaron expresiones subjetivas (*"fehacientemente"*, *"demostrada"*, *"Demostración"*) en `results/round_O_notes.md`.
2. **Formulación descriptiva neutral:**
   - *Los pasos 16862 y 16872 del transcript muestran la invocación de `replace_file_content` para insertar `'backend': 'pytorch_gpu_tf32'` en `results/final/final_model_metrics.json` y `results/fase6/e3_logit_adjustment_results.json`* [EVIDENCIA: results/round_P_evidence.txt:18,19].
   - Dicha adición coincide con lo registrado en `results/round_K_evidence.txt:103,106` [EVIDENCIA: results/round_P_evidence.txt:22,23].
3. **Comprobación de índices y líneas en `transcript_full.jsonl`:**
   - Las llamadas a `replace_file_content` se ubican en las líneas físicas 16862 y 16872 de `transcript_full.jsonl` (cuyo campo interno `step_index` es 16283 y 16293) [EVIDENCIA: results/round_P_evidence.txt:18,19].
   - Las líneas cuyo `step_index` es exactamente 16862 y 16872 (líneas físicas 17441 y 17451) corresponden a operaciones `VIEW_FILE` (inspección de log) y `RUN_COMMAND` (inspección de procesos) [EVIDENCIA: results/round_P_evidence.txt:14,15].
4. **Registro en notas:**
   - Se añadió *"Errata P3"* al final de `results/round_O_notes.md`.

---

## P4. Auditoría de Latencia, Discrepancias y Procedencia

1. **Claves y valores comparados (Actual vs Backup Round H):**
   - **`results/final/edge_latency_benchmark.json` (actual):**
     * Mediana latencia ONNX CPU: **125.18 ms** (p95: 175.99 ms) [EVIDENCIA: results/round_P_evidence.txt:42].
     * Mediana latencia PyTorch GPU: **33.87 ms** (p95: 40.85 ms) [EVIDENCIA: results/round_P_evidence.txt:50].
     * Paridad ONNX vs PyTorch (`max_diff_logits`): **2.51e-06** [EVIDENCIA: results/round_P_evidence.txt:31].
     * Tamaño checkpoint PyTorch `.pth`: **60.888 MB** (60,887,888 bytes) [EVIDENCIA: results/round_P_evidence.txt:27].
     * Metadatos: `generated_by`: `scripts/reproduce_discrepancies.py`, `generated_at`: `2026-10-16T13:47:17.752905+00:00` [EVIDENCIA: results/round_P_evidence.txt:55,56].
   - **`backup/round_H_final/results/final/edge_latency_benchmark.json` (backup):**
     * Mediana latencia ONNX CPU: **8.73 ms** (p95: 10.19 ms) [EVIDENCIA: results/round_P_evidence.txt:76].
     * Mediana latencia PyTorch GPU: **10.24 ms** (p95: 11.75 ms) [EVIDENCIA: results/round_P_evidence.txt:84].
     * Paridad ONNX vs PyTorch (`max_diff_logits`): **7.28e-04** (0.000728) [EVIDENCIA: results/round_P_evidence.txt:65].
     * Tamaño checkpoint PyTorch `.pth`: **60.908 MB** (60,908,274 bytes) [EVIDENCIA: results/round_P_evidence.txt:61].
2. **Grep en los informes (`reports/*.md`):**
   - `"125.18"`: **0 coincidencias** en todos los informes de `reports/` [EVIDENCIA: results/round_P_evidence.txt:95 a 104].
   - `"33.87"`: **0 coincidencias** en todos los informes de `reports/` [EVIDENCIA: results/round_P_evidence.txt:95 a 104].
   - `"8.68"`: **8 coincidencias** en los informes oficiales de tesis:
     * `reports/fase5.md:45,77,93` [EVIDENCIA: results/round_P_evidence.txt:95,96,98].
     * `reports/informe_final_consolidado.md:16,58,73` [EVIDENCIA: results/round_P_evidence.txt:100,101,102].
     * `reports/resumen_ejecutivo.md:13,26` [EVIDENCIA: results/round_P_evidence.txt:103,104].
   - `"10.44"`: **2 coincidencias** en los informes:
     * `reports/fase5.md:80,93` [EVIDENCIA: results/round_P_evidence.txt:97,98].
   - `"edge_latency_benchmark"`: **0 coincidencias en los 6 informes oficiales de tesis** (`fase3.md`, `fase4.md`, `fase5.md`, `fase6.md`, `resumen_ejecutivo.md`, `informe_final_consolidado.md`). La única mención figura en el archivo auxiliar interno de auditoría `reports/fase7.md:21` [EVIDENCIA: results/round_P_evidence.txt:99].
3. **Fila de procedencia de 8.68 ms y 10.44 ms:**
   - Proviene de la Fila 1 de `results/tables/edge_onnx_benchmark_master.csv` [EVIDENCIA: results/round_P_evidence.txt:94], donde constan: `mediana_latencia_cpu_ms: 8.68`, `p95_latencia_cpu_ms: 10.76`, `mediana_latencia_gpu_ms: 10.44`, `p95_latencia_gpu_ms: 12.71`.
4. **Respuestas a las preguntas de auditoría:**
   - **¿Qué archivo alimenta las cifras de latencia de los 6 informes?**
     El archivo `results/tables/edge_onnx_benchmark_master.csv` alimenta directamente la latencia de CPU nativa host (8.68 ms) y GPU (10.44 ms). La latencia titular web (118.52 ms WASM) es alimentada por `results/final/node_web_compat_report.json`.
   - **¿Algún informe cita `edge_latency_benchmark.json`?**
     Ninguno de los 6 informes oficiales de tesis cita dicho archivo.
   - **¿Qué script generó ese JSON el 2026-10-16T13:47Z?**
     Leído literalmente del campo `generated_by` (sin afirmarlo como verdad intrínseca): `scripts/reproduce_discrepancies.py` [EVIDENCIA: results/round_P_evidence.txt:55].
   - **Causa de las variaciones (8.73→125.18 ms, 10.24→33.87 ms, parity 7.28e-4→2.51e-6, .pth 60.908→60.888 MB):**
     **[CAUSA NO ESTABLECIDA]**. No existe registro o commit en el repositorio que documente el entorno de ejecución exacto ni la causa causal de esta reescritura. El archivo JSON permanece intacto, sin edición.

---

## P5. Clasificación de Archivos en la Raíz del Repositorio

1. **Clasificación automatizada de los 40 archivos detectados en raíz [EVIDENCIA: results/round_P_evidence.txt:106]:**
   - **(a) Archivos de proyecto (8 archivos)** [EVIDENCIA: results/round_P_evidence.txt:108]:
     `.gitignore`, `PROMPT.md`, `README.md`, `app.py`, `fase2_notebook_final_consolidado.ipynb`, `optuna_search_fase_b.ipynb`, `requirements.txt`, `utils_hpo.py`.
   - **(b) Archivos sensibles o binarios (2 archivos)** [EVIDENCIA: results/round_P_evidence.txt:118]:
     `.env`, `optuna_fase_b.db`.
   - **(c) Archivos de restos o temporales (30 archivos)** [EVIDENCIA: results/round_P_evidence.txt:122]:
     `backup_block0.py`, `cell_16_code.py`, `cell_17_code.py`, `cell_17_source.py`, `create_optuna_nb.py`, `eval_optuna_test.py`, `eval_test.log`, `eval_test_2.log`, `eval_test_final.log`, `eval_test_final_v2.log`, `extract_preview.py`, `extracted_metrics.txt`, `final_verification_metrics.txt`, `nbconvert_log.txt`, `print_pareto.py`, `prompt_fase3_full.txt`, `prompt_fase3_section.txt`, `run_manual_baseline.py`, `scratch_cells_2_5.py`, `scratch_errors.txt`, `scratch_fase3.txt`, `summary.md`, `test_block0.py`, `test_cuda.py`, `test_loaders.txt`, `test_mock.py`, `train_final.log`, `train_final_ascii.log`, `train_final_optuna.py`, `verification_metrics.txt`.
   - **Verificación:** 8 (proyecto) + 2 (sensibles/binarios) + 30 (restos) = 40 archivos en total [EVIDENCIA: results/round_P_evidence.txt:154].
2. **Estado de `.gitignore` y exclusión de archivos sensibles:**
   - La ejecución de `git check-ignore -v .env optuna_fase_b.db` imprime literalmente:
     `.gitignore:75:.env .env` [EVIDENCIA: results/round_P_evidence.txt:155].
   - `.env` se encuentra efectivamente ignorado por la regla de la línea 75 de `.gitignore`.
   - `optuna_fase_b.db` no es ignorado por `.gitignore` (el archivo ignora `ehthumbs.db` y `Thumbs.db`, pero no contiene `*.db` genérico).
   - El contenido completo y literal de `.gitignore` fue impreso en la evidencia [EVIDENCIA: results/round_P_evidence.txt:156-262].
   - Ningún archivo fue movido ni modificado.

---

## P6. Trazabilidad de Métricas Exclusivas TF32 en `check_consistency_v6.py`

Las líneas de `scripts/check_consistency_v6.py` donde se extraen y formatean dinámicamente las cifras exclusivas de TF32 son [EVIDENCIA: results/round_P_evidence.txt:263-288]:

1. **3.3604** (`fig_ratio_tf32 = f"{fer_ratio_tf32:.4f}x"`):
   - `scripts/check_consistency_v6.py:1146`: `fer_ratio_tf32 = bt['backends']['pytorch_gpu_tf32']['fer_test']['disgust_ratio']` [EVIDENCIA: results/round_P_evidence.txt:266].
2. **0.7639** (`fig_f1_raf_tf32`):
   - `scripts/check_consistency_v6.py:1153`: `fig_f1_raf_tf32 = f"{fm_data['test_raf_metrics']['f1_macro']:.4f}"` [EVIDENCIA: results/round_P_evidence.txt:273].
3. **0.3983** (`fig_f1_fer_tf32`):
   - `scripts/check_consistency_v6.py:1154`: `fig_f1_fer_tf32 = f"{fm_data['test_fer_metrics']['f1_macro']:.4f}"` [EVIDENCIA: results/round_P_evidence.txt:274].
4. **0.0363** (`fig_ece_raf_tf32`):
   - `scripts/check_consistency_v6.py:1162`: `ece_raf_val = pt_rows[pt_rows['dataset'].str.contains('RAF')]['ece_15'].values[0]` [EVIDENCIA: results/round_P_evidence.txt:282].
5. **0.3099** (`fig_ece_fer_tf32`):
   - `scripts/check_consistency_v6.py:1163`: `ece_fer_val = pt_rows[pt_rows['dataset'].str.contains('FER')]['ece_15'].values[0]` [EVIDENCIA: results/round_P_evidence.txt:283].
---

## Errata Ronda Q (Q3)

### Errata Q3.a (Atribución causal en P1)
- En la sección P1.1 y P1.2 de estas notas se afirmó que la discrepancia de 32 a 37 entradas *"correspondía a un conteo preliminar manual desactualizado"* y que *"la tabla repite intencionalmente 3 tokens con distinto motivo justificado"*.
- **Corrección:** Ambas afirmaciones carecen de evidencia documental directa en el repositorio; el motivo de la discrepancia previa y de la duplicación de tokens es formalmente **[CAUSA NO ESTABLECIDA]**.

### Errata Q3.b (Tamaños en bytes y unidades MiB vs MB en P4)
- En la sección P4.1 de estas notas se listaron conteos de bytes aproximados erróneos (derivados de multiplicar por $10^6$).
- **Corrección y cálculo exacto con `os.stat`:**
  * Checkpoint PyTorch (`models/final/best_model_trial21_seed42.pth`): **63,845,578 bytes** [EVIDENCIA: results/round_Q_evidence.txt:383]. Equivalente exacto: **60.887887954711914 MiB** (base binaria $1024^2$) o **63.845578 MB** (base decimal $10^6$) [EVIDENCIA: results/round_Q_evidence.txt:384,385].
  * Modelo ONNX (`models/final/best_model_trial21_seed42.onnx`): **63,580,262 bytes** [EVIDENCIA: results/round_Q_evidence.txt:388]. Equivalente exacto: **60.634862899780273 MiB** (base binaria $1024^2$) o **63.580262 MB** (base decimal $10^6$) [EVIDENCIA: results/round_Q_evidence.txt:389,390].
  * **Aclaración de unidades:** El campo `file_sizes_mb` en los JSONs de benchmark está calculado en MiB (bytes / $1024^2$). En `results/tables/edge_onnx_benchmark_master.csv` se explicita que 60.63 MiB corresponde a 63.58 MB en base decimal.

### Errata Q3.c (Precisión sobre texto de Ronda O y líneas del transcript en P3)
- En la sección P3.1 de estas notas se indicó *"Se eliminaron expresiones subjetivas... en results/round_O_notes.md"*.
- **Corrección:** Dicha afirmación es inexacta, pues el cuerpo original de `round_O_notes.md` permanece intacto y preserva dichos términos en las líneas 29, 42, 43 y 45 [EVIDENCIA: results/round_Q_evidence.txt:391-394]. Lo exacto es indicar que los términos fueron **reformulados en errata**.
- Asimismo, la redacción *"pasos 16862 y 16872"* se sustituye con precisión por: **"líneas físicas 16862 y 16872 (step_index 16283 y 16293)"** del archivo `transcript_full.jsonl`.

### Errata Q3.d (Evidencia de procedencia de 118.52 ms en P4)
- La afirmación de que la latencia titular web (118.52 ms WASM) es alimentada por `results/final/node_web_compat_report.json` cuenta con evidencia directa:
  * `results/final/node_web_compat_report.json:10`: `"median_latency_wasm_ms": 118.52` [EVIDENCIA: results/round_Q_evidence.txt:400].
  * `scripts/make_reports.py:1225`: `med_w = val(b, '118.52', 'results/final/node_web_compat_report.json', 'median_latency_wasm_ms', 118.52)` [EVIDENCIA: results/round_Q_evidence.txt:425].
