Ver errata en round_N_notes.md

# Notas de Auditoría Técnica y Resolución de Defectos — Ronda M

**Fecha de Auditoría:** 17 de Octubre de 2026  
**Titular Oficial del Proyecto:** ONNX CPU FP32 (RAF-DB Test Acc: **84.16%**, FER-2013 Test Acc: **48.57%**)  
**Referencia de Entrenamiento:** PyTorch GPU TF32 (RAF-DB Test Acc: **84.22%**, FER-2013 Test Acc: **48.58%**)  
**Protocolo:** Reglas R16, R20, R22, R23, R24, R25, R26, R27, R28, R29. Toda explicación causal cuenta con cita de evidencia directa `[EVIDENCIA: archivo:línea]` o se cataloga formalmente como `[CAUSA NO ESTABLECIDA]`.

---

## M1. Corrección de Etiqueta Falsa en Comparación de Tres Familias (§4 Informe Final)

- **Defecto Identificado:** En `reports/informe_final_consolidado.md` (§4), la redacción indicaba `"4.58x frente a 3.36x del híbrido bajo inferencia PyTorch GPU TF32"`. La cifra `4.58x` corresponde a la CNN Pura evaluada en ONNX Runtime CPU FP32 (`results/final/three_families_statistical_comparison.json:44`), por lo que contrastarla contra `3.36x` atribuyendo la frase a PyTorch GPU TF32 constituía una etiqueta de backend inconsistente [EVIDENCIA: results/final/three_families_statistical_comparison.json:44, 264].
- **Resolución Metodológica:**
  * En `scripts/make_reports.py` (`make_informe`), se unificó la lectura de ambos ratios de predicción de sobrepredicción de Asco en FER-2013 directamente desde `results/final/three_families_statistical_comparison.json`: ratio CNN Pura = **4.58x** y ratio Híbrido = **3.37x**, bajo el rótulo unificado `backend_onnx_name` ("ONNX CPU FP32") [EVIDENCIA: scripts/make_reports.py:1174-1175].
  * En `reports/CHANGELOG_numeros.md` (línea 99), se explicitó que el ratio previo de 3.36x a 3.94x en el experimento E3 se calculó `bajo inferencia PyTorch GPU TF32`.
- **Verificación Léxica de la Regla M1:**
  * El comando `git grep --no-index -n "3.36x" -- reports/*.md` ejecutado en el arnés [EVIDENCIA: results/round_M_evidence.txt:2-7] confirma exactamente 5 ocurrencias en todo el corpus de reportes (`CHANGELOG_numeros.md:99`, `informe_final_consolidado.md:24, 67`, `resumen_ejecutivo.md:21, 37`).
  * Cada una de las 5 líneas restantes lleva explícitamente el rótulo `PyTorch` en la misma línea.

---

## M2. Supresión de Doble Redondeo en Falsos Positivos de Asco y Validador de Desglose

- **Defecto Identificado:** En `reports/informe_final_consolidado.md` (§3), el desglose de falsos positivos de Asco reportaba `72 imágenes (19.2%)` para Fear en FER ($72/374$) y `23 imágenes (13.4%)` para Neutral en RAF ($23/171$). Los porcentajes aritméticamente exactos a 1 decimal son $72/374 = 19.2513...\% \rightarrow \mathbf{19.3\%}$ y $23/171 = 13.4502...\% \rightarrow \mathbf{13.5\%}$. La distorsión se debía a un doble redondeo en cascada: `scripts/generate_disgust_breakdown_onnx.py` redondeaba a 2 decimales (`round(..., 2)`) y el generador de reportes truncaba a 1 decimal.
- **Resolución Técnica:**
  * Se modificó `scripts/generate_disgust_breakdown_onnx.py` (línea 52) para almacenar el valor porcentual como flotante exacto sin redondear (`float(count / total_pred * 100.0)`) [EVIDENCIA: results/round_M_evidence.txt:11-12].
  * Se reejecutó el generador, registrando en `results/final/disgust_breakdown_onnx.json`: Fear FER = `19.25133689839572%` y Neutral RAF = `13.450292397660817%` [EVIDENCIA: results/final/disgust_breakdown_onnx.json:34, 114].
  * `scripts/make_reports.py` formatea una sola vez a 1 decimal (`{pct:.1f}%`), produciendo `19.3%` y `13.5%` en `reports/informe_final_consolidado.md` (§3) [EVIDENCIA: reports/informe_final_consolidado.md:38, 49].
- **Validador en Arnés y Sabotaje 14:**
  * Se añadió a `scripts/check_consistency_v6.py` la sección 4 de validación de desgloses: para toda línea con el patrón `N imágenes (P%)`, recalcula dinámicamente $P_{\text{recomp}} = \text{round}(N / N_{\text{total}} \times 100.0, 1)$ contra el total declarado de la sección ($N=374$ para FER, $N=171$ para RAF) y genera un error fatal si $|P_{\text{texto}} - P_{\text{recomp}}| > 0.05\%$.
  * Se implementó el **Sabotaje 14**: sustituye en memoria `72 imágenes (19.3%)` por `72 imágenes (19.2%)`.
  * La ejecución `python scripts/check_consistency_v6.py --sabotage 14` falló inmediatamente detectando la discrepancia de doble redondeo e imprimió el conteo de 1 sustitución [EVIDENCIA: results/round_M_evidence.txt:160, 179, 181].

---

## M3. Implementación Estricta de la Regla R27 y Arnés de Sabotajes 12 y 13

- **Implementación de la Regla R27 en Verificador:**
  * Se integró en `scripts/check_consistency_v6.py` (Sección 5) la auditoría obligatoria de backend en cifras exclusivas:
    1. Cifras exclusivas de PyTorch GPU TF32: `84.22` y `48.58`. Todo renglón no-encabezado que las contenga debe portar la etiqueta `PyTorch` (case-insensitive) en la misma línea.
    2. Cifra exclusiva de sobrepredicción PyTorch: `3.36x`. No puede figurar en frases u oraciones atribuidas al backend ONNX, y toda mención en texto o tabla requiere el rótulo `PyTorch` en la misma línea.
- **Validación mediante Sabotajes:**
  * **Sabotaje 12:** Suprime el rótulo `PyTorch` en la línea con `84.22` de `reports/informe_final_consolidado.md`. La corrida `--sabotage 12` reportó 1 sustitución y falló con `VIOLACIÓN R27: Línea con cifra exclusiva PyTorch ('84.22' / '48.58') no lleva el rótulo 'PyTorch' en la misma línea` [EVIDENCIA: results/round_M_evidence.txt:329, 346, 348].
  * **Sabotaje 13:** Sustituye `3.37x` por `3.36x` en la oración ONNX de `reports/informe_final_consolidado.md` (§4). La corrida `--sabotage 13` reportó 1 sustitución y falló con `VIOLACIÓN R27: Cifra exclusiva PyTorch '3.36x' atribuida a backend ONNX sin rótulo 'PyTorch'` y discrepancia en disco [EVIDENCIA: results/round_M_evidence.txt:508, 515, 517].

---

## M4. Receta del Modelo Final y Trazabilidad sin Modificación de Entrenamiento

### M4.a Cita del Transcript del IDE
- Se inspeccionó el transcript `transcript_full.jsonl` de la conversación originaria (`742dba0c-27cb-4e9a-8184-0d52f6e7238c`), hallándose la trazabilidad de ejecución:
  * **Paso 7465 (Línea 8054):** Comando `run_command` con `CommandLine: .\venv\Scripts\python.exe scripts/train_exact_trial21.py`, lanzado como proceso asíncrono en background con ID `task-7466` [EVIDENCIA: results/round_M_evidence.txt:521].
  * **Paso 7585 (Línea 8172):** Notificación de culminación exitosa de `task-7466`, confirmando el guardado del checkpoint óptimo en `models/final/best_model_trial21_seed42.pth` en la época 24 tras un tiempo de ejecución de 27.17 minutos [EVIDENCIA: results/round_M_evidence.txt:522].
  * **Conclusión:** Se verifica que `models/final/best_model_trial21_seed42.pth` fue producido de forma directa por `scripts/train_exact_trial21.py`.

### M4.b Tabla Campo a Campo de `scripts/train_exact_trial21.py` vs `results/optuna_v2/trials.csv`
- El script `scripts/audit_trial21_exact_parity.py` analizó la lectura en disco sin números hardcodeados (Regla R20), arrojando paridad con tolerancia $< 1 \times 10^{-12}$:

| Campo | Línea en Script | Valor en `trials.csv` | Estado ($<10^{-12}$) | Verificación Independiente |
| :--- | :--- | :--- | :--- | :--- |
| `seed` | 93 | `42` | **IGUAL** | Log (`train_log_trial21_seed42.csv`) / Auto-reporte |
| `lr_backbone` | 94 | `0.00033135906021` | **IGUAL** | Log (`train_log_trial21_seed42.csv:lr`) |
| `lr_head` | 95 | `0.00035355720201` | **IGUAL** | Auto-reporte (`final_model_metrics.json`) |
| `weight_decay` | 96 | `0.02286497624154` | **IGUAL** | Auto-reporte (`final_model_metrics.json`) |
| `dropout` | 97 | `0.35513205617283` | **IGUAL** | Auto-reporte (`final_model_metrics.json`) |
| `loss_type` | 98 | `class_balanced` | **IGUAL** | Auto-reporte (`final_model_metrics.json`) |
| `beta` | 99 | `0.97452547061382` | **IGUAL** | Auto-reporte (`final_model_metrics.json`) |
| `w_surprise_mult` | 100 | `1.57996710868262` | **IGUAL** | Auto-reporte (`final_model_metrics.json`) |
| `label_smoothing` | 101 | `0.10069552272400` | **IGUAL** | Auto-reporte (`final_model_metrics.json`) |
| `scheduler` | 102 | `plateau` | **IGUAL** | Log (`train_log_trial21_seed42.csv`: reducciones de LR en épocas 18, 27, 30) |

### M4.c Depuración Causal en `results/round_K_notes.md`
- Conforme a la Regla R28, se eliminaron todas las afirmaciones hipotéticas presentadas como hechos:
  * Línea 92: Se eliminó `"heredada de variante preliminar v0"`, reemplazándose por `[CAUSA NO ESTABLECIDA]`.
  * Línea 101: Se suprimió la frase que atribuía la derivación de `archive_v0` a `train_final_model.py`, clasificándola formalmente como `[CAUSA NO ESTABLECIDA]`.
  * Línea 136: Se purgó el párrafo de `"Causa Raíz"` de K5, sustituyéndose por `* **Causa Raíz:** [CAUSA NO ESTABLECIDA].` [EVIDENCIA: results/round_M_evidence.txt:545].

### M4.d Corrección del Valor Espurio 48.65% y Trazabilidad de Origen
- En `results/round_K_notes.md` (línea 64), figuraba erróneamente la cifra `48.65%`. Los datos oficiales de inferencia PyTorch GPU TF32 registran `48.58%` [EVIDENCIA: results/final/backend_table.json:35].
- **Origen Documentado:** En `transcript_full.jsonl` (Línea 13484, Paso 12898), la tarea `task-12896` evaluó el ajuste de logits con $\tau=0.25$, reportando un Recall de Asco (Disgust) en FER-2013 de exactamente $54 / 111 = \mathbf{48.6486\%}$ (~$48.65\%$). Dicha cifra fue confundida inadvertidamente con la exactitud global del modelo. Se corrigió formalmente el valor por `48.58%`.

---

## M5. Auditoría e Inclusión de `reports/CHANGELOG_numeros.md` en el Verificador v6

### M5.a Cobertura Completa de 7 Archivos
- Se incluyó `reports/CHANGELOG_numeros.md` dentro de `report_files` en `scripts/check_consistency_v6.py`.
- La tabla de cobertura numérica reporta ahora formalmente los **7 archivos** del corpus [EVIDENCIA: results/round_M_evidence.txt:694-706]:
  * Total de tokens auditados: **1,565 tokens** (1,336 en manifiesto, 85.4%, y 229 en lista blanca, 14.6%).
  * Valores sin verificar en todos los archivos: **0**.
  * Resultado global: `[ÉXITO] Verificación completada sin discrepancias (0 errores, 0 valores sin verificar)`.

### M5.b Salida Antes de Corregir
- Antes del saneamiento, la inclusión de `reports/CHANGELOG_numeros.md` arrojaba violaciones de términos triunfalistas (`concluyente*` en L91 y L144) e inconsistencias numéricas derivadas de la sección §11.2 preliminar (2,584 muestras base, $z=+3.15$, mención a paso 10861) y valores obsoletos de MobileViT (0.7712 / 0.3831).

### M5.c Depuración y Recorte Metodológico
- Se eliminó íntegramente la subsección §11.2 obsoleta.
- En §4, se sustituyó la discrepancia previa por la tabla de flips leída directamente de datos empíricos (`results/final/backend_flips.json`):
  * RAF-DB Test (2 flips de argmax, $b=2, c=0$): Índice 2258 (Neutral real, margen top-2 ONNX: 0.002728); Índice 2725 (Sad real, margen top-2 ONNX: 0.000803) [EVIDENCIA: results/final/backend_flips.json:raf_test.flips].
  * FER-2013 Test (1 flip que altera exactitud, $b=1, c=0$): Índice 219 (Angry real, margen top-2 ONNX: 0.000127); más 4 discrepancias de error conjunto (índices 355, 1650, 2452, 7110) [EVIDENCIA: results/final/backend_flips.json:fer_test.flips].
- En §10, se reemplazaron los valores de F1 de MobileViT por los oficiales de `three_families_statistical_comparison.json`: RAF Acc = **84.65%**, FER Acc = **47.17%**, F1-Macro RAF = **0.7569**, F1-Macro FER = **0.3824** [EVIDENCIA: results/final/three_families_statistical_comparison.json:29, 249].
- Todas las causas declaradas portan `[EVIDENCIA: archivo:línea]` o `[CAUSA NO ESTABLECIDA]`.

---

## M6. Auditoría de `scripts/ensure_r13_metadata.py` y Procedencia de JSONs

- **Inspección del Script:** El contenido íntegro y literal de `scripts/ensure_r13_metadata.py` fue capturado sin modificaciones en `results/round_M_evidence.txt` (líneas 712-789). El script no se ejecutó en ninguna etapa de la presente auditoría conforme a la restricción M0.
- **Comparación contra `backup/round_H_final` y `git HEAD`:**
  * En `git HEAD`, el directorio `results/` no está rastreado por control de versiones (`git status --porcelain results/` retorna vacío) [EVIDENCIA: results/round_M_evidence.txt:816].
  * Al contrastar `results/*.json` contra `backup/round_H_final/results`, se determinó que:
    - **10 archivos JSON son idénticos** bit a bit a su respaldo de Ronda H.
    - **5 archivos JSON son nuevos:** `fase6/occlusion_raw.json`, `fase6/occlusion_raw_controls.json`, `final/backend_table.json`, `final/disgust_breakdown_onnx.json`, `legacy_sin_procedencia/occlusion_controlled_results.json`.
    - **6 archivos JSON difieren:** `environment.json`, `fase6/landmarks_distribution_audit.json`, `final/confusion_matrices_three_families.json`, `final/disgust_breakdown_official.json`, `final/final_model_statistical_tests.json`, `optuna_v2/baseline_weights_audit.json` [EVIDENCIA: results/round_M_evidence.txt:794-814].
- **Aislamiento de Flujos:** La búsqueda `git grep` confirma que ningún script activo de generación, reporte o auditoría invoca `ensure_r13_metadata.py` [EVIDENCIA: results/round_M_evidence.txt:818-820].

---

## M7. Trazabilidad de Entregables y Estado Final

1. `results/round_M_evidence.txt`: Generado de forma automatizada mediante `scripts/generate_round_m_evidence.py`, sin prosa ni literales hardcodeados. Incorpora al final el contenido íntegro de `results/final/backend_table.json` (líneas 823-1378) y `results/final/disgust_breakdown_onnx.json` (líneas 1381-1478).
2. `results/round_M_notes.md`: El presente documento con explicaciones técnicas, trazabilidad documental y justificación causal rigurosa.
3. `results/round_K_scripts.diff`: Regenerado mediante `scripts/regenerate_round_k_scripts_diff.py` aplicando `git diff --no-index` archivo por archivo contra `backup/round_H_final/scripts/`.
