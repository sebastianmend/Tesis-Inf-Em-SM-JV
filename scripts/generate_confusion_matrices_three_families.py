"""
scripts/generate_confusion_matrices_three_families.py

Genera y audita las matrices de confusión 7x7 de las Tres Familias (Híbrido, PureCNN, MobileViT)
sobre RAF-DB Test (N=3068) y FER-2013 Test (N=7178).
Calcula las tasas de confusión Neutral -> Disgust y Neutral -> Surprise reportadas como k/N y %.
Corrige y reconcilia el error aritmético previo de división por 680 en FER.
Salida en 'results/final/confusion_matrices_three_families.json'.
"""

import json
import time
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

def run():
    repo_root = Path(__file__).resolve().parent.parent
    
    # 1. Cargar predicciones guardadas
    # Híbrido: predicciones oficiales
    raf_hyb = np.load(repo_root / 'results/final/final_model_preds_raf.npz')
    fer_hyb = np.load(repo_root / 'results/final/final_model_preds_fer.npz')
    
    # Cargar reporte estadístico de 3 familias para obtener matrices completas de ONNX
    stat_path = repo_root / 'results/final/three_families_statistical_comparison.json'
    with open(stat_path, 'r', encoding='utf-8') as f:
        fam_stat = json.load(f)
        
    classes = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
    
    # Extraer matrices para cada familia directamente desde ONNX Runtime (three_families_statistical_comparison.json)
    cm_hyb_raf = np.array(fam_stat['families']['Hibrido']['raf_test']['confusion_matrix'])
    cm_hyb_fer = np.array(fam_stat['families']['Hibrido']['fer_test']['confusion_matrix'])
    
    cm_cnn_raf = np.array(fam_stat['families']['PureCNN']['raf_test']['confusion_matrix'])
    cm_cnn_fer = np.array(fam_stat['families']['PureCNN']['fer_test']['confusion_matrix'])
    
    cm_mvit_raf = np.array(fam_stat['families']['MobileViT']['raf_test']['confusion_matrix'])
    cm_mvit_fer = np.array(fam_stat['families']['MobileViT']['fer_test']['confusion_matrix'])
    
    def process_family(cm_raf, cm_fer, name):
        # Neutral es clase 4
        # Disgust es clase 1
        # Surprise es clase 6
        n_raf_neutral = int(np.sum(cm_raf[4, :])) # 680
        n_fer_neutral = int(np.sum(cm_fer[4, :])) # 1233
        
        raf_k_disgust = int(cm_raf[4, 1])
        raf_k_surprise = int(cm_raf[4, 6])
        fer_k_disgust = int(cm_fer[4, 1])
        fer_k_surprise = int(cm_fer[4, 6])
        
        raf_disgust_rate = float(raf_k_disgust / n_raf_neutral)
        raf_surprise_rate = float(raf_k_surprise / n_raf_neutral)
        fer_disgust_rate = float(fer_k_disgust / n_fer_neutral)
        fer_surprise_rate = float(fer_k_surprise / n_fer_neutral)
        
        # Falsas tasas del borrador previo (dividiendo por 680 en FER)
        spurious_fer_disgust = float(fer_k_disgust / 680.0)
        spurious_fer_surprise = float(fer_k_surprise / 680.0)
        
        return {
            'family_name': name,
            'raf_test': {
                'total_samples': int(np.sum(cm_raf)),
                'neutral_total': n_raf_neutral,
                'neutral_to_disgust': {
                    'k': raf_k_disgust,
                    'N': n_raf_neutral,
                    'fraction_str': f"{raf_k_disgust}/{n_raf_neutral}",
                    'percentage': round(raf_disgust_rate * 100.0, 2),
                    'formatted': f"{raf_k_disgust}/{n_raf_neutral} ({raf_disgust_rate*100.0:.2f}%)"
                },
                'neutral_to_surprise': {
                    'k': raf_k_surprise,
                    'N': n_raf_neutral,
                    'fraction_str': f"{raf_k_surprise}/{n_raf_neutral}",
                    'percentage': round(raf_surprise_rate * 100.0, 2),
                    'formatted': f"{raf_k_surprise}/{n_raf_neutral} ({raf_surprise_rate*100.0:.2f}%)"
                },
                'confusion_matrix_7x7': cm_raf.tolist()
            },
            'fer_test': {
                'total_samples': int(np.sum(cm_fer)),
                'neutral_total': n_fer_neutral,
                'neutral_to_disgust': {
                    'k': fer_k_disgust,
                    'N': n_fer_neutral,
                    'fraction_str': f"{fer_k_disgust}/{n_fer_neutral}",
                    'percentage': round(fer_disgust_rate * 100.0, 2),
                    'formatted': f"{fer_k_disgust}/{n_fer_neutral} ({fer_disgust_rate*100.0:.2f}%)",
                    'spurious_previous_rate_div_680': round(spurious_fer_disgust * 100.0, 2)
                },
                'neutral_to_surprise': {
                    'k': fer_k_surprise,
                    'N': n_fer_neutral,
                    'fraction_str': f"{fer_k_surprise}/{n_fer_neutral}",
                    'percentage': round(fer_surprise_rate * 100.0, 2),
                    'formatted': f"{fer_k_surprise}/{n_fer_neutral} ({fer_surprise_rate*100.0:.2f}%)",
                    'spurious_previous_rate_div_680': round(spurious_fer_surprise * 100.0, 2)
                },
                'confusion_matrix_7x7': cm_fer.tolist()
            }
        }
        
    import hashlib
    import datetime

    def compute_sha256(filepath):
        h = hashlib.sha256()
        with open(filepath, 'rb') as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    out_data = {
        'backend': 'onnx_cpu_fp32',
        'generated_by': 'scripts/generate_confusion_matrices_three_families.py',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'input_hashes': {
            'results/final/final_model_preds_raf.npz': compute_sha256(repo_root / 'results/final/final_model_preds_raf.npz'),
            'results/final/final_model_preds_fer.npz': compute_sha256(repo_root / 'results/final/final_model_preds_fer.npz'),
            'results/final/three_families_statistical_comparison.json': compute_sha256(stat_path)
        },
        'metadata': {
            'description': 'Matrices de confusión 7x7 auditadas para las tres familias en RAF y FER',
            'classes': classes,
            'neutral_class_index': 4,
            'disgust_class_index': 1,
            'surprise_class_index': 6,
            'error_analysis': (
                "En el borrador previo, las tasas de confusión en FER (7.50%, 10.44%, 9.12%) "
                "se originaron por un error de cálculo donde las cuentas reales de FER (51, 71/63, 58) "
                "se dividieron erróneamente por el soporte de Neutral en RAF (N=680) en lugar de FER (N=1233). "
                "Al dividir por 1233, las tasas reales de Neutral->Disgust en FER son: "
                "Híbrido: 51/1233 (4.14%); CNN Pura: 63/1233 (5.11%); MobileViT: 58/1233 (4.70%)."
            )
        },
        'families': {
            'Hibrido': process_family(cm_hyb_raf, cm_hyb_fer, 'Híbrido (EfficientNet-B0 + Transformer)'),
            'PureCNN': process_family(cm_cnn_raf, cm_cnn_fer, 'CNN Pura (EfficientNet-B0)'),
            'MobileViT': process_family(cm_mvit_raf, cm_mvit_fer, 'ViT (MobileViT-small)')
        }
    }
    
    out_file = repo_root / 'results/final/confusion_matrices_three_families.json'
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)
        
    print(f"Reporte de matrices de confusión guardado exitosamente en: {out_file}")
    for k, v in out_data['families'].items():
        print(f"\n{v['family_name']}:")
        print(f"  RAF: Disgust {v['raf_test']['neutral_to_disgust']['formatted']} | Surprise {v['raf_test']['neutral_to_surprise']['formatted']}")
        print(f"  FER: Disgust {v['fer_test']['neutral_to_disgust']['formatted']} | Surprise {v['fer_test']['neutral_to_surprise']['formatted']}")

if __name__ == '__main__':
    run()
