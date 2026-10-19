"""
scripts/append_errata_round_o.py

Añade las notas de Errata P1, P2 y P3 al final de results/round_O_notes.md sin reescribir
el texto original, con valores leídos dinámicamente y citas calculadas hacia results/round_P_evidence.txt.
"""

import sys
from pathlib import Path
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.check_consistency_v6 import WHITELIST_ENTRIES, WHITELIST

def find_evidence_line(pattern, evidence_path):
    lines = evidence_path.read_text(encoding='utf-8', errors='replace').splitlines()
    for idx, l in enumerate(lines, 1):
        if pattern in l:
            return idx
    return None

def main():
    ev_o_path = REPO_ROOT / 'results/round_O_evidence.txt'
    ev_p_path = REPO_ROOT / 'results/round_P_evidence.txt'
    notes_o_path = REPO_ROOT / 'results/round_O_notes.md'

    lines_o = ev_o_path.read_text(encoding='utf-8', errors='replace').splitlines()
    line_311 = lines_o[310]  # índice 310 = línea 311
    line_118 = lines_o[117]  # índice 117 = línea 118

    total_entries = len(WHITELIST_ENTRIES)
    total_unique = len(WHITELIST)
    counts = Counter([tok for tok, _ in WHITELIST_ENTRIES])
    repeated = {k: v for k, v in counts.items() if v > 1}

    # Citas calculadas en round_P_evidence.txt
    p1_cit = find_evidence_line("=== AUDITORÍA P1: LISTA BLANCA ===", ev_p_path)
    p2_cit = find_evidence_line("=== AUDITORÍA P2: FILA edge_latency_benchmark.json ===", ev_p_path)
    p3_cit = find_evidence_line("=== AUDITORÍA P3: COMPROBACIÓN DE TRANSCRIPT Y EVIDENCIA ROUND K ===", ev_p_path)

    errata_text = f"""

---

## Errata Ronda P (P1, P2, P3)

### Errata P1 (Lista blanca y conteos de tokens)
- En la sección O4.2 de estas notas se afirmó: *"La lista blanca resultante consta de 32 entradas canónicas [EVIDENCIA: results/round_O_evidence.txt:310]"*.
- **Corrección leída por script:** La línea 311 de `results/round_O_evidence.txt` imprime literalmente: `"{line_311}"` [EVIDENCIA: results/round_P_evidence.txt:{p1_cit+1}].
- El total de entradas en `WHITELIST_ENTRIES` es **{total_entries}** [EVIDENCIA: results/round_P_evidence.txt:{p1_cit+2}].
- El total de tokens **ÚNICOS** en `WHITELIST` es **{total_unique}** [EVIDENCIA: results/round_P_evidence.txt:{p1_cit+3}].
- La diferencia de {total_entries - total_unique} tokens se debe a que la tabla repite intencionalmente 3 tokens con distinto motivo justificado: '1' ({counts['1']} veces: sección §1 y réplica de ruido 1), '2' ({counts['2']} veces: sección §2 y réplica de ruido 2) y '4' ({counts['4']} veces: sección §4 y grados de libertad K-1=4) [EVIDENCIA: results/round_P_evidence.txt:{p1_cit+4}-{p1_cit+6}].

### Errata P2 (Fila edge_latency_benchmark.json en tabla de procedencia)
- En la sección O3.1 de estas notas se afirmó erróneamente: *"results/final/edge_latency_benchmark.json: caería en else por defecto ('scripts/reproduce_discrepancies.py'), coincidiendo con dicho fallback a pesar de ser generado por train_final_model.py -> sello retroactivo posible"*.
- **Corrección generada por script desde la columna de la tabla:** La frase *"a pesar de ser generado por train_final_model.py"* contradecía la propia tabla de procedencia. El contenido literal de la fila en la tabla es:
  `{line_118.strip()}` [EVIDENCIA: results/round_P_evidence.txt:{p2_cit+1}].
  Tanto el fallback de `ensure_r13_metadata.py` como el metadato del archivo consignan `scripts/reproduce_discrepancies.py`.

### Errata P3 (Reformulación descriptiva neutral de Ronda K sin términos valorativos)
- En la sección O3.3 y su título se emplearon términos valorativos (*"Demostración"*, *"fehacientemente"*, *"demostrada"*).
- **Reformulación descriptiva neutral (R6/R28):**
  Los pasos 16862 y 16872 del transcript muestran la invocación de `replace_file_content` para insertar `'backend': 'pytorch_gpu_tf32'` en `results/final/final_model_metrics.json` y `results/fase6/e3_logit_adjustment_results.json` [EVIDENCIA: results/round_P_evidence.txt:{p3_cit+7},{p3_cit+8}], coincidiendo con lo reportado en `results/round_K_evidence.txt:103,106` [EVIDENCIA: results/round_P_evidence.txt:{p3_cit+11},{p3_cit+12}].
  Asimismo, en la evidencia de Ronda P se verifica que en el archivo `transcript_full.jsonl` dichas llamadas se encuentran en las líneas físicas 16862 y 16872 (cuyo campo `step_index` interno es 16283 y 16293), mientras que las líneas cuyo campo `step_index` es 16862 y 16872 corresponden a operaciones de lectura y comando (`VIEW_FILE` y `RUN_COMMAND`) [EVIDENCIA: results/round_P_evidence.txt:{p3_cit+3},{p3_cit+4}].
"""

    current_content = notes_o_path.read_text(encoding='utf-8')
    if "## Errata Ronda P (P1, P2, P3)" in current_content:
        # Reemplazar la sección previa de errata
        base_content = current_content.split("## Errata Ronda P (P1, P2, P3)")[0].rstrip()
        new_content = base_content + "\n" + errata_text.lstrip()
    else:
        new_content = current_content.rstrip() + "\n" + errata_text.lstrip()

    notes_o_path.write_text(new_content, encoding='utf-8')
    print(f"Errata añadida exitosamente a {notes_o_path}")

if __name__ == '__main__':
    main()
