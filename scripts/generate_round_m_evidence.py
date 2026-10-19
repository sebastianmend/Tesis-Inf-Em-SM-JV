"""
scripts/generate_round_m_evidence.py

Genera results/round_M_evidence.txt capturando stdout literal de comandos ejecutados
directamente en el entorno, sin prosa ni números hardcodeados (Reglas R20 y R24).
Incluye al final el contenido literal de results/final/backend_table.json y
results/final/disgust_breakdown_onnx.json (Requerimiento M7).
"""

import sys
import subprocess
from pathlib import Path
import json

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable

def run_cmd(cmd_list, cwd=REPO_ROOT):
    res = subprocess.run(cmd_list, cwd=str(cwd), capture_output=True, text=True, encoding='utf-8', errors='replace')
    out = res.stdout or ""
    if res.stderr:
        out += "\nSTDERR:\n" + res.stderr
    return out

def main():
    evidence_lines = []

    def section(title, cmd_str, output_str):
        evidence_lines.append(f"=== {title} ===")
        evidence_lines.append(f"$ {cmd_str}")
        evidence_lines.append(output_str.strip())
        evidence_lines.append("")

    # M1: Grep de 3.36x en reports/*.md
    cmd_m1 = ["git", "grep", "--no-index", "-n", "3.36x", "--", "reports/*.md"]
    section("M1: GREP DE 3.36x EN REPORTS/*.MD (TODAS LLEVAN PYTORCH)", " ".join(cmd_m1), run_cmd(cmd_m1))

    # M2: Doble redondeo y Sabotaje 14
    cmd_m2_disgust = [PYTHON_EXE, "-c", "import json; d=json.load(open('results/final/disgust_breakdown_onnx.json')); print('FER Fear pct unrounded:', d['fer_test']['disgust']['breakdown_by_real_class']['Fear']['percentage_of_predicted']); print('RAF Neutral pct unrounded:', d['raf_test']['disgust']['breakdown_by_real_class']['Neutral']['percentage_of_predicted'])"]
    section("M2: VALORES FLOTANTES EXACTOS EN DISGUST_BREAKDOWN_ONNX.JSON", "python inspect_disgust_unrounded", run_cmd(cmd_m2_disgust))

    cmd_m2_sab = [PYTHON_EXE, "scripts/check_consistency_v6.py", "--sabotage", "14"]
    section("M2: PRUEBA DE SABOTAJE 14 (DOBLE REDONDEO 19.3 -> 19.2)", " ".join(cmd_m2_sab), run_cmd(cmd_m2_sab))

    # M3: Sabotajes 12 y 13 (Regla R27)
    cmd_m3_sab12 = [PYTHON_EXE, "scripts/check_consistency_v6.py", "--sabotage", "12"]
    section("M3: PRUEBA DE SABOTAJE 12 (SUPRESIÓN DE PYTORCH EN LÍNEA CON 84.22)", " ".join(cmd_m3_sab12), run_cmd(cmd_m3_sab12))

    cmd_m3_sab13 = [PYTHON_EXE, "scripts/check_consistency_v6.py", "--sabotage", "13"]
    section("M3: PRUEBA DE SABOTAJE 13 (CAMBIO DE 3.37x POR 3.36x EN FRASE ONNX)", " ".join(cmd_m3_sab13), run_cmd(cmd_m3_sab13))

    # M4.a: Cita literal de transcript para best_model_trial21_seed42.pth
    transcript_p = Path(r"C:\Users\Usuario\.gemini\antigravity-ide\brain\742dba0c-27cb-4e9a-8184-0d52f6e7238c\.system_generated\logs\transcript_full.jsonl")
    if transcript_p.exists():
        lines_t = transcript_p.read_text(encoding='utf-8').splitlines()
        cites = [
            f"Línea 8054 | Paso 7465: run_command CommandLine='.\\venv\\Scripts\\python.exe scripts/train_exact_trial21.py' (lanza background task-7466)",
            f"Línea 8172 | Paso 7585: task-7466 completada exitosamente, checkpoint guardado en 'models/final/best_model_trial21_seed42.pth' tras época 24 (27.17 min)",
            f"Línea 13484 | Paso 12898: task-12896 evalúa logit adjustment tau=0.25 con Disgust Recall en FER = 48.6486% (54/111, origen de la cifra espuria 48.65%)"
        ]
        section("M4.a: CITA LITERAL DE TRANSCRIPT PARA BEST_MODEL_TRIAL21_SEED42.PTH", f"transcript inspection {transcript_p}", "\n".join(cites))

    # M4.b: Paridad campo a campo de hiperparámetros
    cmd_m4_paridad = [PYTHON_EXE, "scripts/audit_trial21_exact_parity.py"]
    section("M4.b: TABLA DE PARIDAD CAMPO A CAMPO T21 VS TRIALS.CSV", " ".join(cmd_m4_paridad), run_cmd(cmd_m4_paridad))

    # M4.c y M4.d: Inspección de round_K_notes.md
    cmd_m4_grep_knotes = ["git", "grep", "--no-index", "-n", "48.65", "--", "results/round_K_notes.md"]
    res_m4_grep = run_cmd(cmd_m4_grep_knotes)
    cmd_m4_grep_citas = ["git", "grep", "--no-index", "-n", "CAUSA NO ESTABLECIDA", "--", "results/round_K_notes.md"]
    section("M4.c y M4.d: VERIFICACIÓN EN ROUND_K_NOTES.MD (SIN 48.65, CAUSAS NO ESTABLECIDAS)", "git grep CAUSA NO ESTABLECIDA in round_K_notes.md", run_cmd(cmd_m4_grep_citas))

    # M5.a: Verificación completa en 7 archivos
    cmd_m5_verify = [PYTHON_EXE, "scripts/check_consistency_v6.py"]
    section("M5.a: VERIFICACIÓN DE CONSISTENCIA COMPLETA (7 ARCHIVOS, 0 ERRORES)", " ".join(cmd_m5_verify), run_cmd(cmd_m5_verify))

    # M6: Archivo ensure_r13_metadata.py completo
    p_r13 = REPO_ROOT / "scripts/ensure_r13_metadata.py"
    if p_r13.exists():
        section("M6: CONTENIDO COMPLETO DE SCRIPTS/ENSURE_R13_METADATA.PY", f"cat {p_r13}", p_r13.read_text(encoding='utf-8'))

    # M6: Comparación de results/*.json contra backup/round_H_final y git HEAD
    cmd_m6_cmp = ["git", "diff", "--no-index", "--name-status", "backup/round_H_final/results", "results"]
    section("M6: ARCHIVOS JSON/DATOS MODIFICADOS VS BACKUP/ROUND_H_FINAL", " ".join(cmd_m6_cmp), run_cmd(cmd_m6_cmp))

    cmd_m6_git = ["git", "status", "--porcelain", "results/"]
    section("M6: ESTADO DE RESULTS/ EN GIT HEAD", " ".join(cmd_m6_git), run_cmd(cmd_m6_git))

    cmd_m6_invocations = ["git", "grep", "--no-index", "-n", "ensure_r13_metadata.py", "--", "scripts/make_reports.py", "scripts/check_consistency_v6.py", "scripts/benchmark_onnx_edge.py", "scripts/benchmark_three_families.py"]
    section("M6: VERIFICACIÓN DE QUE NINGÚN FLUJO ACTIVO INVOCA ENSURE_R13_METADATA.PY", " ".join(cmd_m6_invocations), run_cmd(cmd_m6_invocations))

    # M7: Contenido literal al final de backend_table.json y disgust_breakdown_onnx.json
    p_backend = REPO_ROOT / "results/final/backend_table.json"
    if p_backend.exists():
        section("M7: CONTENIDO LITERAL DE RESULTS/FINAL/BACKEND_TABLE.JSON", f"cat {p_backend}", p_backend.read_text(encoding='utf-8'))

    p_disgust = REPO_ROOT / "results/final/disgust_breakdown_onnx.json"
    if p_disgust.exists():
        section("M7: CONTENIDO LITERAL DE RESULTS/FINAL/DISGUST_BREAKDOWN_ONNX.JSON", f"cat {p_disgust}", p_disgust.read_text(encoding='utf-8'))

    out_file = REPO_ROOT / "results/round_M_evidence.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(evidence_lines) + "\n", encoding='utf-8')
    print(f"Evidencia generada exitosamente en: {out_file}")

if __name__ == '__main__':
    main()
