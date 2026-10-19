"""
scripts/regenerate_round_k_scripts_diff.py

Regenera results/round_K_scripts.diff ejecutando git diff --no-index archivo por archivo
contra backup/round_H_final/ (Regla R16: diffs literales, nunca retipeados).
Incluye run_occlusion_k4.py, generate_backend_table.py y los scripts nuevos de Ronda N.
"""

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SCRIPTS_TO_DIFF = [
    'scripts/compute_final_model_stats.py',
    'scripts/run_fase6_experiments.py',
    'results/metrics/prob_metrics.py',
    'scripts/recompute_families_from_predictions.py',
    'scripts/analyze_cv_test_results.py',
    'scripts/generate_confusion_matrices_three_families.py',
    'scripts/make_reports.py',
    'scripts/check_consistency_v6.py',
    'scripts/generate_disgust_breakdown_onnx.py',
    'scripts/audit_trial21_exact_parity.py',
    'scripts/run_occlusion_k4.py',
    'scripts/generate_backend_table.py',
    'scripts/generate_backend_flips.py',
    'scripts/audit_provenance_round_n.py',
    'scripts/audit_m4_transcript.py',
    'scripts/resolve_evidence_citations.py',
    'scripts/generate_round_n_evidence.py',
    'scripts/generate_round_n_notes.py',
    'scripts/audit_timestamps_o2.py',
    'scripts/generate_round_o_evidence.py',
    'scripts/generate_round_o_notes.py',
    'scripts/regenerate_round_k_scripts_diff.py'
]

def main():
    out_diff = REPO_ROOT / 'results/round_K_scripts.diff'
    diff_sections = []

    for rel_path in SCRIPTS_TO_DIFF:
        backup_p = REPO_ROOT / 'backup/round_H_final' / rel_path
        curr_p = REPO_ROOT / rel_path
        if not curr_p.exists():
            continue

        backup_arg = str(backup_p) if backup_p.exists() else '/dev/null'
        cmd = ['git', 'diff', '--no-index', backup_arg, str(curr_p)]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding='utf-8', errors='replace')
        if res.stdout.strip():
            header = f"# ==============================================================================\n# git diff --no-index {backup_arg} {rel_path}\n# =============================================================================="
            diff_sections.append(header)
            diff_sections.append(res.stdout.strip())

    out_diff.write_text("\n\n".join(diff_sections) + "\n", encoding='utf-8')
    print(f"Diff regenerado exitosamente en: {out_diff}")

if __name__ == '__main__':
    main()
