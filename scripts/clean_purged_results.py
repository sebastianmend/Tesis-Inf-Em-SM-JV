"""
scripts/clean_purged_results.py

Regenera y limpia los archivos de results/ afectados por valores manuales según la Regla R10 (Bloque E1):
1. 'results/final/final_model_metrics.json':
   - Elimina el desglose manual archivado (370/36 FER y 163 suma RAF).
   - Inserta el desglose derivado estrictamente de las fuentes primarias ('results/final/disgust_breakdown_official.json').
   - Calcula 'training_time_min' derivado directamente de 'training_time_sec' / 60.
2. 'results/tables/edge_onnx_benchmark_master.csv':
   - Elimina las columnas añadidas a mano: 'tamano_disco_decimal_mb', 'tiempo_entrenamiento_min', 'diferencia_logits_disgust_sample01'.
   - Actualiza la explicación de 3.86 ms a 'ORIGEN NO IDENTIFICADO' conforme al reporte de reproducción.
"""

import json
from pathlib import Path
import pandas as pd

repo_root = Path(__file__).resolve().parent.parent

def clean_final_model_metrics():
    fm_path = repo_root / 'results/final/final_model_metrics.json'
    breakdown_path = repo_root / 'results/final/disgust_breakdown_official.json'

    with open(fm_path, 'r', encoding='utf-8') as f:
        fm = json.load(f)

    with open(breakdown_path, 'r', encoding='utf-8') as f:
        official_breakdown = json.load(f)

    # 1. Calcular tiempo de entrenamiento en minutos derivado de training_time_sec
    training_time_sec = fm['training_time_sec']
    training_time_min = round(training_time_sec / 60.0, 2)
    fm['training_time_min'] = training_time_min

    # 2. Reemplazar desglose manual por el oficial de fuentes primarias
    fm['disgust_confusion_breakdown'] = {
        'source_npz': {
            'raf': 'results/final/final_model_preds_raf.npz',
            'fer': 'results/final/final_model_preds_fer.npz'
        },
        'raf_test': {
            'total_pred_disgust': official_breakdown['raf_test']['total_pred_disgust'],
            'total_real_disgust': official_breakdown['raf_test']['total_real_disgust'],
            'sum_counts_check': official_breakdown['raf_test']['sum_counts_check'],
            'true_positives': official_breakdown['raf_test']['true_positives'],
            'recall': official_breakdown['raf_test']['recall'],
            'pred_real_ratio': official_breakdown['raf_test']['pred_real_ratio'],
            'pred_counts_by_real_class': {
                k: v['count'] for k, v in official_breakdown['raf_test']['breakdown_by_real_class'].items()
            }
        },
        'fer_test': {
            'total_pred_disgust': official_breakdown['fer_test']['total_pred_disgust'],
            'total_real_disgust': official_breakdown['fer_test']['total_real_disgust'],
            'sum_counts_check': official_breakdown['fer_test']['sum_counts_check'],
            'true_positives': official_breakdown['fer_test']['true_positives'],
            'recall': official_breakdown['fer_test']['recall'],
            'pred_real_ratio': official_breakdown['fer_test']['pred_real_ratio'],
            'pred_counts_by_real_class': {
                k: v['count'] for k, v in official_breakdown['fer_test']['breakdown_by_real_class'].items()
            }
        }
    }

    with open(fm_path, 'w', encoding='utf-8') as f:
        json.dump(fm, f, indent=2)
    print(f"Limpio y actualizado: {fm_path}")

def clean_edge_benchmark_csv():
    csv_path = repo_root / 'results/tables/edge_onnx_benchmark_master.csv'
    df = pd.read_csv(csv_path)

    # Eliminar columnas manuales
    cols_to_drop = ['tamano_disco_decimal_mb', 'tiempo_entrenamiento_min', 'diferencia_logits_disgust_sample01']
    for c in cols_to_drop:
        if c in df.columns:
            df = df.drop(columns=[c])

    # Actualizar explicacion_gpu_386_vs_1024_ms
    df['explicacion_gpu_386_vs_1024_ms'] = (
        "ORIGEN NO IDENTIFICADO: La cifra 3.86 ms no figura en ningún archivo de resultados, benchmark reproducible "
        "ni commit histórico del repositorio. La latencia empírica oficial en GPU batch=1 con sincronización estricta "
        "CUDA es 10.44 ms (p95: 12.71 ms)."
    )

    df.to_csv(csv_path, index=False)
    print(f"Limpio y actualizado: {csv_path}")

def main():
    print("=== PURGA Y REGENERACIÓN DE VALORES ESCRITOS A MANO (E1) ===")
    clean_final_model_metrics()
    clean_edge_benchmark_csv()
    print("Purga completada exitosamente bajo Regla R10.")

if __name__ == '__main__':
    main()
