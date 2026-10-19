"""
scripts/generate_round_o_notes.py

Genera results/round_O_notes.md en cumplimiento estricto de:
- Regla R28: Citas causales con evidencia o causa no establecida.
- Regla R32: Cada cita [EVIDENCIA: archivo:línea] la calcula el script buscando la cadena.
- Sin utilizar la palabra prohibida.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.resolve_evidence_citations import find_citation

def main():
    ev_file = 'results/round_O_evidence.txt'
    # O2: Timestamps y 48.65%
    cit_t8054 = find_citation(ev_file, 'Paso 7465): created_at')
    cit_t8172 = find_citation(ev_file, 'Paso 7584): created_at')
    cit_t8172_raw = find_citation(ev_file, 'step_index":7584')
    cit_pth_mtime = find_citation(ev_file, 'models/final/best_model_trial21_seed42.pth: mtime=')
    cit_csv_mtime = find_citation(ev_file, 'results/final/train_log_trial21_seed42.csv: mtime=')
    cit_t13484 = find_citation(ev_file, 'Paso 12902): created_at')
    cit_grep4865 = find_citation(ev_file, 'results/round_K_notes.md:64:')

    # O3: Procedencia y Sello Retroactivo
    cit_json_audit = find_citation(ev_file, 'cv/test_metrics/cv_test_statistical_report.json         | contenido distinto')
    cit_solo_meta = find_citation(ev_file, 'environment.json                                        | solo metadatos')
    cit_table_retro = find_citation(ev_file, 'SELLO RETROACTIVO (6 ARCHIVOS OBJETIVO)')
    cit_fmm_retro = find_citation(ev_file, 'results/final/final_model_metrics.json                  | scripts/train_final_model.py')
    cit_diff_fmm = find_citation(ev_file, 'final_model_metrics.json" "b/')
    cit_diff_e3 = find_citation(ev_file, 'e3_logit_adjustment_results.json" "b/')
    cit_diff_cv = find_citation(ev_file, 'cv_test_statistical_report.json" "b/')
    cit_diff_tf = find_citation(ev_file, 'three_families_statistical_comparison.json" "b/')
    cit_diff_el = find_citation(ev_file, 'edge_latency_benchmark.json" "b/')
    cit_grep_legacy = find_citation(ev_file, 'ensure_r13_metadata EN scripts')

    # O4: Verificador
    cit_wl_header = find_citation(ev_file, 'LISTA BLANCA COMPLETA DE TOKENS')
    cit_total_tok = find_citation(ev_file, 'TOTAL                                | 1239')
    cit_verif_ok = find_citation(ev_file, 'completada sin discrepancias (0 errores')
    cit_sab15_pass = find_citation(ev_file, '[PASS PRUEBA DE SABOTAJE 15]')

    # O5 & O6
    cit_root_count = find_citation(ev_file, 'Total de archivos sueltos en raiz:')
    cit_git_results = find_citation(ev_file, '?? results/')
    cit_diff_regen = find_citation(ev_file, 'Diff regenerado exitosamente en:')

    notes_content = f"""# Notas de Auditoría y Trazabilidad — Ronda O

## O1. Errata de la Ronda M

1. **Notificación en `results/round_M_notes.md`:**
   - Se añadió como primera línea de `results/round_M_notes.md` la referencia formal requerida: *"Ver errata en round_N_notes.md"*.
2. **Correcciones Documentadas en `results/round_N_notes.md` (con Citas Calculadas):**
   - **Pasos de Transcript:** M reportó *"Paso 7585 (Línea 8172)"* y *"Paso 12898 (Línea 13484)"*. La evidencia cruda demuestra que la línea 8172 corresponde al **Paso 7584** con el texto literal `Evaluando FER-2013 Test. Concluyendo en breves segundos.` {cit_t8172_raw}, y la línea 13484 corresponde al **Paso 12902** {cit_t13484}.
   - **Conteo de JSONs que Difieren:** M afirmó *"6 archivos JSON difieren"*. La auditoría sistemática de procedencia arroja **8 de contenido distinto** y **4 solo metadatos** frente a `backup/round_H_final` ({cit_json_audit}, {cit_solo_meta}).
   - **Estado de Control de Versiones:** M afirmó que `git status --porcelain results/` retornaba vacío. La ejecución real devuelve `?? results/` {cit_git_results}, confirmando que `results/` no está rastreado por Git.

---

## O2. Redacción Rigurosa de N1 (Timestamps y Cifra 48.65%)

1. **Texto Literal y Timestamps de Entrenamiento:**
   - Se removió de la descripción de la línea 8172 la frase *"inmediatamente previo al guardado del checkpoint de la época 24"*, dejando el texto crudo del transcript {cit_t8172_raw}.
   - **Cómputo de Fechas y Horas (`os.stat` y conversión UTC a hora local -05:00):**
     * Línea 8054 (Paso 7465, invocación `scripts/train_exact_trial21.py`): `created_at` UTC = `2026-10-14T22:41:20Z` | Hora local = `2026-10-14 17:41:20-05:00` {cit_t8054}.
     * Checkpoint óptimo (`models/final/best_model_trial21_seed42.pth`): `mtime` = `2026-10-14 18:02:30.134774-05:00` (epoch 1792018950.1347744) {cit_pth_mtime}.
     * Registro de entrenamiento (`results/final/train_log_trial21_seed42.csv`): `mtime` = `2026-10-14 18:07:40.184146-05:00` (epoch 1792019260.1841464) {cit_csv_mtime}.
     * Línea 8172 (Paso 7584, notificación en transcript): `created_at` UTC = `2026-10-14T23:08:40Z` | Hora local = `2026-10-14 18:08:40-05:00` {cit_t8172}.
2. **Trazabilidad Causal de la Cifra 48.65%:**
   - La redacción en `results/round_N_notes.md` y en `results/round_K_notes.md:64` {cit_grep4865} se unificó rigurosamente conforme a R28:
     *"coincide numéricamente con el recall de Disgust en tau=0.25; el origen del error de transcripción es [CAUSA NO ESTABLECIDA]"*.

---

## O3. Procedencia de JSONs y Demostración de Edición en Ronda K

1. **Auditoría de Metadatos y Sello Retroactivo:**
   - Se suprimió la columna tipeada "Generador" de `scripts/audit_provenance_round_n.py`.
   - Se construyó la tabla comparativa contra `scripts/_legacy_no_usar/ensure_r13_metadata.py` {cit_table_retro}:
     * `results/final/final_model_metrics.json`: en MAPPING (`scripts/train_final_model.py`) -> **sello retroactivo posible** {cit_fmm_retro}.
     * `results/fase6/e3_logit_adjustment_results.json`: en MAPPING (`scripts/run_fase6_experiments.py`) -> **sello retroactivo posible**.
     * `results/cv/test_metrics/cv_test_statistical_report.json`: en MAPPING (`scripts/compute_cv_test_statistics.py`) -> **sello retroactivo posible**.
     * `results/final/three_families_statistical_comparison.json`: caería en `else` por defecto, pero porta `scripts/recompute_families_from_predictions.py` escrito directamente por su propio generador -> **no**.
     * `results/final/edge_latency_benchmark.json`: caería en `else` por defecto (`scripts/reproduce_discrepancies.py`), coincidiendo con dicho fallback a pesar de ser generado por `train_final_model.py` -> **sello retroactivo posible**.
     * `results/reports_manifest.json`: omitido explícitamente (`continue`) -> **no**.
2. **Diffs Literales de `results/diffs_N/`:**
   - Contenido íntegro incorporado a la evidencia para: `final_model_metrics.diff` {cit_diff_fmm}, `e3_logit_adjustment_results.diff` {cit_diff_e3}, `cv_test_statistical_report.diff` {cit_diff_cv}, `three_families_statistical_comparison.diff` {cit_diff_tf} y `edge_latency_benchmark.diff` {cit_diff_el}.
3. **Demostración de Edición Manual en Ronda K para `final_model_metrics` y `e3`:**
   - El transcript `transcript_full.jsonl` de la sesión de Ronda K documenta fehacientemente en sus pasos 16862 y 16872 la invocación interactiva de la herramienta `replace_file_content` para insertar `'backend': 'pytorch_gpu_tf32'` en ambos archivos JSON (instrucciones: *"Add backend field"* y *"Add backend field to e3 results"*).
   - Ninguno de los dos scripts generadores (`scripts/train_final_model.py` o `scripts/run_fase6_experiments.py`) reescribió estos archivos: `train_final_model.py` no contiene la clave `backend` en su código fuente, y en ambos archivos los campos `generated_at` (`2026-10-15T21:31:29` y `2026-10-15T21:31:12`) permanecen inalterados desde Ronda H.
   - Por tanto, el diff observado en ambos archivos corresponde de manera demostrada a la edición manual realizada en Ronda K para cumplir la verificación de backend R25 registrada en `results/round_K_evidence.txt:103,106`.

---

## O4. Verificador de Consistencia Numérica y Depuración de Lista Blanca

1. **Cálculo Dinámico de Cifras Exclusivas TF32:**
   - Se eliminaron las asignaciones fijas en `scripts/check_consistency_v6.py`. Las cifras se cargan dinámicamente de sus fuentes primarias nombradas:
     * `3.3604x`: calculado desde `results/final/backend_table.json` (`backends.pytorch_gpu_tf32.fer_test.disgust_ratio`).
     * `0.7639` y `0.3983` (F1-Macro TF32): calculados desde `results/final/final_model_metrics.json` (`test_raf_metrics.f1_macro` y `test_fer_metrics.f1_macro`).
     * `0.0363` y `0.3099` (ECE TF32): calculados desde `results/tables/prob_metrics_master.csv` (`final_model_pytorch` en RAF y FER).
2. **Depuración de Entradas con Cero Usos:**
   - Se retiraron las 7 entradas de lista blanca con 0 usos (`1.3`, `3.1`, `3.2`, `3.3`, `95`, `2.776445`, `255.0`).
   - La lista blanca resultante consta de **32 entradas canónicas** {cit_wl_header}.
3. **Métricas de Cobertura Oficiales (Impresas por el Verificador):**
   - **Total de tokens auditados:** **1,239 tokens** (**1,113 en manifiesto, 89.8%**, y **126 en lista blanca, 10.2%**) {cit_total_tok}.
   - **Sin verificar en los 6 informes:** **0**.
   - **Discrepancias o errores:** **0 errores** {cit_verif_ok}.
   - **Prueba de Sabotaje 15:** Confirmada exitosamente ante omisión de `PyTorch` con `0.3983` {cit_sab15_pass}.

---

## O5. Estado de Archivos en Raíz

- Conteo ejecutado mediante comando en disco {cit_root_count}: **40 archivos sueltos en raíz**. No se modificaron ni movieron archivos adicionales.

---

## O6. Regeneración de `results/round_K_scripts.diff`

- Diff regenerado en `results/round_K_scripts.diff` {cit_diff_regen} incorporando `scripts/generate_round_n_notes.py`, `scripts/audit_timestamps_o2.py`, `scripts/generate_round_o_evidence.py`, `scripts/generate_round_o_notes.py` y `scripts/regenerate_round_k_scripts_diff.py`.
"""

    out_path = REPO_ROOT / 'results/round_O_notes.md'
    out_path.write_text(notes_content.strip() + '\n', encoding='utf-8')
    print(f"Notas Ronda O generadas exitosamente en {out_path}")

if __name__ == '__main__':
    main()
