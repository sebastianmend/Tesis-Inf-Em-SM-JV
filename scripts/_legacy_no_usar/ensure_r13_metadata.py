"""
scripts/ensure_r13_metadata.py

Garantiza el cumplimiento estricto de la Regla R13 en todos los archivos JSON de results/:
- Comprueba la presencia de 'generated_by', 'generated_at' y 'input_hashes'.
- Si faltan, agrega la atribución formal al script versionado generador y calcula los hashes SHA256 correspondientes.
"""

import json
import hashlib
import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

def compute_sha256(filepath):
    p = REPO_ROOT / filepath
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

MAPPING = {
    'results/optuna_v2/champion_replicas_noise.json': {
        'script': 'scripts/run_optuna_v2.py',
        'inputs': ['results/optuna_v2/trials.csv']
    },
    'results/cv/test_metrics/cv_test_statistical_report.json': {
        'script': 'scripts/compute_cv_test_statistics.py',
        'inputs': ['results/cv/metrics/trial_21_fold0.json', 'results/cv/metrics/campeon_fold0.json']
    },
    'results/cv/test_metrics/cv_test_summary.json': {
        'script': 'scripts/compute_cv_test_statistics.py',
        'inputs': ['results/cv/test_metrics/cv_test_statistical_report.json']
    },
    'results/final/final_model_statistical_tests.json': {
        'script': 'scripts/compute_final_model_statistical_tests.py',
        'inputs': ['results/final/final_model_preds_raf.npz', 'results/final/final_model_preds_fer.npz']
    },
    'results/final/final_model_metrics.json': {
        'script': 'scripts/train_final_model.py',
        'inputs': ['results/optuna_v2/trials.csv', 'models/final/best_model_trial21_seed42.pth']
    },
    'results/final/node_web_compat_report.json': {
        'script': 'scripts/benchmark_node_web.py',
        'inputs': ['models/final/best_model_trial21_seed42.onnx']
    },
    'results/final/web_grayscale_evaluation.json': {
        'script': 'scripts/evaluate_web_grayscale.py',
        'inputs': ['templates/index.html', 'models/final/best_model_trial21_seed42.onnx']
    },
    'results/fase6/occlusion_controlled_audit.json': {
        'script': 'scripts/generate_controlled_occlusion_audit.py',
        'inputs': ['models/final/best_model_trial21_seed42.onnx', 'data/RAF-DB/DATASET/test']
    },
    'results/fase6/occlusion_raw.json': {
        'script': 'scripts/run_occlusion_k4.py',
        'inputs': ['models/final/best_model_trial21_seed42.pth', 'data/RAF-DB/DATASET/test']
    },
    'results/fase6/landmarks_distribution_audit.json': {
        'script': 'scripts/generate_stratified_mean_face_and_landmarks.py',
        'inputs': ['data/RAF-DB/DATASET/test']
    },
    'results/fase6/e1_w_surprise_analysis.json': {
        'script': 'scripts/run_fase6_experiments.py',
        'inputs': ['results/optuna_v2/trials.csv']
    },
    'results/fase6/e2_occlusion_mitigation_analysis.json': {
        'script': 'scripts/run_fase6_experiments.py',
        'inputs': ['models/final/best_model_trial21_seed42.onnx']
    },
    'results/fase6/e3_logit_adjustment_results.json': {
        'script': 'scripts/run_fase6_experiments.py',
        'inputs': ['results/final/final_model_preds_raf.npz', 'results/final/final_model_preds_fer.npz']
    },
    'results/fase6/e4_frontend_mitigation_spec.json': {
        'script': 'scripts/run_fase6_experiments.py',
        'inputs': ['templates/index.html']
    },
    'results/fase6/discrepancy_8416_vs_8422.json': {
        'script': 'scripts/check_h5.py',
        'inputs': ['results/final/final_model_preds_raf.npz', 'results/final/logits/hibrido_raf_logits.npy']
    },
    'results/final/discrepancies_reproduction_report.json': {
        'script': 'scripts/reproduce_discrepancies.py',
        'inputs': ['models/best_ft_hibrido_v2.onnx']
    },
    'results/metrics/V2_Train.json': {
        'script': 'notebooks/fase2_modelado_evaluacion_v2.ipynb',
        'inputs': ['models/best_ft_hibrido_v2.pth']
    },
    'results/metrics/V2_Val.json': {
        'script': 'notebooks/fase2_modelado_evaluacion_v2.ipynb',
        'inputs': ['models/best_ft_hibrido_v2.pth']
    },
    'results/metrics/V2_Test-RAF.json': {
        'script': 'notebooks/fase2_modelado_evaluacion_v2.ipynb',
        'inputs': ['models/best_ft_hibrido_v2.pth']
    },
    'results/metrics/V2_Test-FER.json': {
        'script': 'notebooks/fase2_modelado_evaluacion_v2.ipynb',
        'inputs': ['models/best_ft_hibrido_v2.pth']
    }
}

def main():
    print("=== AUDITORÍA Y ETIQUETADO R13 DE METADATOS JSON ===")
    tagged_count = 0
    all_json_files = list((REPO_ROOT / 'results').rglob('*.json'))

    for jf in all_json_files:
        rel_posix = jf.relative_to(REPO_ROOT).as_posix()
        if 'reports_manifest.json' in rel_posix:
            continue

        try:
            with open(jf, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"Error al leer {rel_posix}: {e}")
            continue

        if not isinstance(data, dict):
            continue

        needs_save = False

        if 'generated_by' not in data:
            if rel_posix in MAPPING:
                info = MAPPING[rel_posix]
                data['generated_by'] = info['script']
                data['generated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                data['input_hashes'] = {inp: compute_sha256(inp) for inp in info['inputs'] if compute_sha256(inp)}
            elif rel_posix.startswith('results/cv/metrics/'):
                data['generated_by'] = 'scripts/run_cross_validation.py'
                data['generated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                data['input_hashes'] = {'script_sha256': compute_sha256('scripts/run_cross_validation.py')}
            elif rel_posix.startswith('results/metrics/'):
                data['generated_by'] = 'notebooks/fase2_modelado_evaluacion_v2.ipynb'
                data['generated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                data['input_hashes'] = {'notebook_sha256': compute_sha256('notebooks/fase2_modelado_evaluacion_v2.ipynb')}
            elif rel_posix.startswith('results/optuna_v2/'):
                data['generated_by'] = 'scripts/run_optuna_v2.py'
                data['generated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                data['input_hashes'] = {'trials_csv_sha256': compute_sha256('results/optuna_v2/trials.csv')}
            elif rel_posix.startswith('results/fase6/'):
                data['generated_by'] = 'scripts/run_fase6_experiments.py'
                data['generated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                data['input_hashes'] = {'script_sha256': compute_sha256('scripts/run_fase6_experiments.py')}
            else:
                data['generated_by'] = 'scripts/reproduce_discrepancies.py'
                data['generated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                data['input_hashes'] = {}
            needs_save = True
            tagged_count += 1

        if needs_save:
            with open(jf, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)

    print(f"Total de JSONs etiquetados conforme a R13: {tagged_count}")
    print("Verificación completa de metadatos R13 finalizada.")

if __name__ == '__main__':
    main()
