"""
scripts/append_errata_round_p.py

Añade la sección 'Errata Ronda Q' al final de results/round_P_notes.md sin reescribir
el cuerpo del documento, con citas [EVIDENCIA] calculadas dinámicamente sobre results/round_Q_evidence.txt.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EV_PATH = REPO_ROOT / 'results/round_Q_evidence.txt'
NOTES_P_PATH = REPO_ROOT / 'results/round_P_notes.md'

def find_line(pattern):
    lines = EV_PATH.read_text(encoding='utf-8', errors='replace').splitlines()
    for idx, l in enumerate(lines, 1):
        if pattern in l:
            return idx
    raise ValueError(f"Patrón no encontrado en round_Q_evidence.txt: {pattern}")

def main():
    cit_bytes_pth = find_line("Archivo PyTorch: models/final/best_model_trial21_seed42.pth")
    cit_bytes_onnx = find_line("Archivo ONNX: models/final/best_model_trial21_seed42.onnx")
    cit_grep_o_29 = find_line("results/round_O_notes.md:29:")
    cit_grep_node_10 = find_line("results/final/node_web_compat_report.json:10:")
    cit_grep_make_1225 = find_line("scripts/make_reports.py:1225:")

    errata_text = f"""

---

## Errata Ronda Q (Q3)

### Errata Q3.a (Atribución causal en P1)
- En la sección P1.1 y P1.2 de estas notas se afirmó que la discrepancia de 32 a 37 entradas *"correspondía a un conteo preliminar manual desactualizado"* y que *"la tabla repite intencionalmente 3 tokens con distinto motivo justificado"*.
- **Corrección:** Ambas afirmaciones carecen de evidencia documental directa en el repositorio; el motivo de la discrepancia previa y de la duplicación de tokens es formalmente **[CAUSA NO ESTABLECIDA]**.

### Errata Q3.b (Tamaños en bytes y unidades MiB vs MB en P4)
- En la sección P4.1 de estas notas se listaron conteos de bytes aproximados erróneos (derivados de multiplicar por $10^6$).
- **Corrección y cálculo exacto con `os.stat`:**
  * Checkpoint PyTorch (`models/final/best_model_trial21_seed42.pth`): **63,845,578 bytes** [EVIDENCIA: results/round_Q_evidence.txt:{cit_bytes_pth+1}]. Equivalente exacto: **60.887887954711914 MiB** (base binaria $1024^2$) o **63.845578 MB** (base decimal $10^6$) [EVIDENCIA: results/round_Q_evidence.txt:{cit_bytes_pth+2},{cit_bytes_pth+3}].
  * Modelo ONNX (`models/final/best_model_trial21_seed42.onnx`): **63,580,262 bytes** [EVIDENCIA: results/round_Q_evidence.txt:{cit_bytes_onnx+1}]. Equivalente exacto: **60.634862899780273 MiB** (base binaria $1024^2$) o **63.580262 MB** (base decimal $10^6$) [EVIDENCIA: results/round_Q_evidence.txt:{cit_bytes_onnx+2},{cit_bytes_onnx+3}].
  * **Aclaración de unidades:** El campo `file_sizes_mb` en los JSONs de benchmark está calculado en MiB (bytes / $1024^2$). En `results/tables/edge_onnx_benchmark_master.csv` se explicita que 60.63 MiB corresponde a 63.58 MB en base decimal.

### Errata Q3.c (Precisión sobre texto de Ronda O y líneas del transcript en P3)
- En la sección P3.1 de estas notas se indicó *"Se eliminaron expresiones subjetivas... en results/round_O_notes.md"*.
- **Corrección:** Dicha afirmación es inexacta, pues el cuerpo original de `round_O_notes.md` permanece intacto y preserva dichos términos en las líneas 29, 42, 43 y 45 [EVIDENCIA: results/round_Q_evidence.txt:{cit_grep_o_29}-{cit_grep_o_29+3}]. Lo exacto es indicar que los términos fueron **reformulados en errata**.
- Asimismo, la redacción *"pasos 16862 y 16872"* se sustituye con precisión por: **"líneas físicas 16862 y 16872 (step_index 16283 y 16293)"** del archivo `transcript_full.jsonl`.

### Errata Q3.d (Evidencia de procedencia de 118.52 ms en P4)
- La afirmación de que la latencia titular web (118.52 ms WASM) es alimentada por `results/final/node_web_compat_report.json` cuenta con evidencia directa:
  * `results/final/node_web_compat_report.json:10`: `"median_latency_wasm_ms": 118.52` [EVIDENCIA: results/round_Q_evidence.txt:{cit_grep_node_10}].
  * `scripts/make_reports.py:1225`: `med_w = val(b, '118.52', 'results/final/node_web_compat_report.json', 'median_latency_wasm_ms', 118.52)` [EVIDENCIA: results/round_Q_evidence.txt:{cit_grep_make_1225}].
"""

    current_content = NOTES_P_PATH.read_text(encoding='utf-8')
    if "## Errata Ronda Q (Q3)" in current_content:
        base_content = current_content.split("## Errata Ronda Q (Q3)")[0].rstrip()
        new_content = base_content + "\n" + errata_text.lstrip()
    else:
        new_content = current_content.rstrip() + "\n" + errata_text.lstrip()

    NOTES_P_PATH.write_text(new_content, encoding='utf-8')
    print(f"Errata Q añadida exitosamente a {NOTES_P_PATH}")

if __name__ == '__main__':
    main()
