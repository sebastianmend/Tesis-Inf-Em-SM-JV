"""
scripts/audit_provenance_round_n.py

Auditoría N5 de procedencia:
- Compara cada JSON de results/ contra backup/round_H_final/results/:
  * generated_by, generated_at, input_hashes
  * hash SHA256 del contenido sin esos tres campos
  * Clasifica cada archivo como: idéntico / nuevo / solo metadatos / contenido distinto
- Guarda los diffs literales en results/diffs_N/<archivo>.diff para los 6 archivos indicados
  e indica en una línea para cada uno el script generador o 'no se sabe'.
- Ejecuta git grep de ensure_r13_metadata en scripts/ y notebooks/.
- Mueve scripts/ensure_r13_metadata.py a scripts/_legacy_no_usar/ (sin borrarlo).
"""

import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

def compute_content_hash(data):
    """Calcula el hash SHA256 del contenido JSON excluyendo metadatos R13."""
    if isinstance(data, dict):
        clean_data = {k: v for k, v in data.items() if k not in ('generated_by', 'generated_at', 'input_hashes')}
    elif isinstance(data, list):
        clean_data = data
    else:
        clean_data = data
    canonical = json.dumps(clean_data, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()

def main():
    results_dir = REPO_ROOT / 'results'
    backup_dir = REPO_ROOT / 'backup/round_H_final/results'
    diffs_dir = REPO_ROOT / 'results/diffs_N'
    diffs_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(list(results_dir.rglob('*.json')))

    print(f"{'Archivo en results/':<55} | {'Clasificación':<18} | Detalle")
    print("-" * 105)

    for p in json_files:
        rel = p.relative_to(results_dir)
        b_p = backup_dir / rel

        rel_str = str(rel).replace('\\', '/')
        if not b_p.exists():
            classification = "nuevo"
            detail = "No existe en backup round_H_final"
        else:
            try:
                curr_data = json.loads(p.read_text(encoding='utf-8'))
                back_data = json.loads(b_p.read_text(encoding='utf-8'))

                if p.read_bytes() == b_p.read_bytes():
                    classification = "idéntico"
                    detail = "Bytes idénticos a backup"
                else:
                    curr_hash = compute_content_hash(curr_data)
                    back_hash = compute_content_hash(back_data)

                    if curr_hash == back_hash:
                        classification = "solo metadatos"
                        detail = "Contenido idéntico, difiere solo en generated_by/at/input_hashes"
                    else:
                        classification = "contenido distinto"
                        detail = "Cifras o estructura interna modificada"
            except Exception as e:
                classification = "error"
                detail = str(e)

        print(f"{rel_str:<55} | {classification:<18} | {detail}")

    # Guardar los 6 diffs literales
    target_diffs = [
        ('final_model_metrics.diff', 'results/final/final_model_metrics.json', 'backup/round_H_final/results/final/final_model_metrics.json'),
        ('e3_logit_adjustment_results.diff', 'results/fase6/e3_logit_adjustment_results.json', 'backup/round_H_final/results/fase6/e3_logit_adjustment_results.json'),
        ('cv_test_statistical_report.diff', 'results/cv/test_metrics/cv_test_statistical_report.json', 'backup/round_H_final/results/cv/test_metrics/cv_test_statistical_report.json'),
        ('three_families_statistical_comparison.diff', 'results/final/three_families_statistical_comparison.json', 'backup/round_H_final/results/final/three_families_statistical_comparison.json'),
        ('edge_latency_benchmark.diff', 'results/final/edge_latency_benchmark.json', 'backup/round_H_final/results/final/edge_latency_benchmark.json'),
        ('reports_manifest.diff', 'results/reports_manifest.json', 'backup/round_H_final/results/reports_manifest.json'),
    ]

    print("\n=== GENERACIÓN DE DIFFS LITERALES EN results/diffs_N/ ===")
    for diff_name, r_rel, b_rel in target_diffs:
        out_diff = diffs_dir / diff_name
        r_path = REPO_ROOT / r_rel
        b_path = REPO_ROOT / b_rel

        cmd = ['git', 'diff', '--no-index', str(b_path), str(r_path)]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace')
        out_diff.write_text(res.stdout, encoding='utf-8')
        print(f"Diff guardado: results/diffs_N/{diff_name} ({len(res.stdout)} bytes)")

    # Tabla de procedencia y análisis de sello retroactivo (O3)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts._legacy_no_usar.ensure_r13_metadata import MAPPING

    print("\n=== ANÁLISIS DE PROCEDENCIA Y SELLO RETROACTIVO (6 ARCHIVOS OBJETIVO) ===")
    col_file = "Archivo en results/"
    col_cur = "generated_by actual"
    col_bac = "generated_by backup"
    col_map = "MAPPING ensure_r13 / else"
    col_con = "Conclusión calculada"
    print(f"{col_file:<55} | {col_cur:<45} | {col_bac:<45} | {col_map:<48} | {col_con:<26}")
    print("-" * 230)

    for _, r_rel, b_rel in target_diffs:
        p_curr = REPO_ROOT / r_rel
        p_back = REPO_ROOT / b_rel

        c_raw = json.loads(p_curr.read_text(encoding='utf-8'))
        b_raw = json.loads(p_back.read_text(encoding='utf-8')) if p_back.exists() else None

        gen_curr = c_raw.get('generated_by', 'ausente') if isinstance(c_raw, dict) else 'ausente'
        gen_back = b_raw.get('generated_by', 'ausente') if isinstance(b_raw, dict) else 'ausente'

        rel_posix = r_rel.replace('\\', '/')
        if 'reports_manifest.json' in rel_posix:
            rule_desc = "omitido explícitamente (continue)"
            conclusion = "no"
        elif rel_posix in MAPPING:
            map_script = MAPPING[rel_posix]['script']
            rule_desc = f"está en MAPPING ('{map_script}')"
            conclusion = "sello retroactivo posible"
        elif rel_posix.startswith('results/cv/metrics/'):
            rule_desc = "prefijo cv/metrics ('scripts/run_cross_validation.py')"
            conclusion = "sello retroactivo posible"
        elif rel_posix.startswith('results/metrics/'):
            rule_desc = "prefijo metrics ('notebooks/fase2_modelado_evaluacion_v2.ipynb')"
            conclusion = "sello retroactivo posible"
        elif rel_posix.startswith('results/optuna_v2/'):
            rule_desc = "prefijo optuna_v2 ('scripts/run_optuna_v2.py')"
            conclusion = "sello retroactivo posible"
        elif rel_posix.startswith('results/fase6/'):
            rule_desc = "prefijo fase6 ('scripts/run_fase6_experiments.py')"
            conclusion = "sello retroactivo posible"
        else:
            rule_desc = "caería en else por defecto ('scripts/reproduce_discrepancies.py')"
            if gen_curr == 'scripts/reproduce_discrepancies.py':
                conclusion = "sello retroactivo posible"
            else:
                conclusion = "no"

        print(f"{r_rel:<55} | {gen_curr:<45} | {gen_back:<45} | {rule_desc:<48} | {conclusion:<26}")

    # Git grep de ensure_r13_metadata en scripts/ y notebooks/
    print("\n=== GIT GREP DE ensure_r13_metadata EN scripts/ Y notebooks/ ===")
    cmd_grep = ['git', 'grep', '--no-index', '-n', 'ensure_r13_metadata', '--', 'scripts/', 'notebooks/']
    res_grep = subprocess.run(cmd_grep, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace')
    if res_grep.stdout.strip():
        print(res_grep.stdout.strip())
    else:
        print("(sin salida)")

    # Mover ensure_r13_metadata.py a scripts/_legacy_no_usar/
    legacy_dir = REPO_ROOT / 'scripts/_legacy_no_usar'
    legacy_dir.mkdir(parents=True, exist_ok=True)
    orig_ensure = REPO_ROOT / 'scripts/ensure_r13_metadata.py'
    dest_ensure = legacy_dir / 'ensure_r13_metadata.py'
    if orig_ensure.exists():
        orig_ensure.rename(dest_ensure)
        print(f"\nMovido: scripts/ensure_r13_metadata.py -> {dest_ensure.relative_to(REPO_ROOT)}")
    else:
        print(f"\nYa movido previamente: {dest_ensure.relative_to(REPO_ROOT)}")

if __name__ == '__main__':
    main()
