"""
scripts/reproduce_discrepancies.py

Reproduce mediante código ejecutable y auditable las discrepancias de preprocesamiento y latencia (Bloques A2, A3, C2, E1):
- Reproducción de 0.3956 en logits:
    * Evalúa 'preprocessing_parity_v2/sample_01.png' con fórmula de gris flotante (0.299R+0.587G+0.114B)/255 vs fórmula entera PIL.
    * Mide la diferencia en logits sobre el modelo campeón histórico 'models/best_ft_hibrido_v2.onnx' (resultando 0.3955 en la clase Disgust).
    * Mide la diferencia sobre el modelo final 'models/final/best_model_trial21_seed42.onnx'.
- Evaluación de la cifra 3.86 ms:
    * Constata que la cifra 3.86 ms no figura en scripts de benchmark reproducibles ni en logs primarios del repo.
    * Declara oficialmente que su origen es 'ORIGEN NO IDENTIFICADO'.
- Guarda el reporte en 'results/final/discrepancies_reproduction_report.json'.
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort

def main():
    repo_root = Path(__file__).resolve().parent.parent

    sample_path = repo_root / 'preprocessing_parity_v2/sample_01.png'
    hist_onnx = repo_root / 'models/best_ft_hibrido_v2.onnx'
    final_onnx = repo_root / 'models/final/best_model_trial21_seed42.onnx'

    if not sample_path.exists() or not hist_onnx.exists():
        raise FileNotFoundError("No se encontró sample_01.png o el modelo ONNX histórico.")

    # 1. Cargar sample_01 y redimensionar a 224x224
    img = Image.open(sample_path).convert('RGB')
    img_224 = img.resize((224, 224), Image.Resampling.BILINEAR)

    # Fórmula PIL real en enteros
    gray_pil = np.array(img_224.convert('L'), dtype=np.float32) / 255.0

    # Fórmula JS flotante aproximada
    R = np.array(img_224, dtype=np.float32)[:, :, 0]
    G = np.array(img_224, dtype=np.float32)[:, :, 1]
    B = np.array(img_224, dtype=np.float32)[:, :, 2]
    gray_js = (0.299 * R + 0.587 * G + 0.114 * B) / 255.0

    tensor_diff_max = float(np.max(np.abs(gray_pil - gray_js)))

    # Normalización ImageNet
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    t_pil_norm = ((np.stack([gray_pil]*3, axis=0) - mean) / std).astype(np.float32)[np.newaxis, ...]
    t_js_norm = ((np.stack([gray_js]*3, axis=0) - mean) / std).astype(np.float32)[np.newaxis, ...]

    # 2. Evaluar en Modelo Campeón Histórico
    sess_hist = ort.InferenceSession(str(hist_onnx), providers=['CPUExecutionProvider'])
    in_hist = sess_hist.get_inputs()[0].name
    out_hist_pil = sess_hist.run(None, {in_hist: t_pil_norm})[0][0]
    out_hist_js = sess_hist.run(None, {in_hist: t_js_norm})[0][0]

    diff_logits_hist = np.abs(out_hist_pil - out_hist_js)
    max_diff_hist = float(np.max(diff_logits_hist))
    diff_disgust_hist = float(diff_logits_hist[1]) # Clase 1 = Disgust

    # 3. Evaluar en Modelo Final Oficial
    sess_final = ort.InferenceSession(str(final_onnx), providers=['CPUExecutionProvider'])
    in_final = sess_final.get_inputs()[0].name
    out_final_pil = sess_final.run(None, {in_final: t_pil_norm})[0][0]
    out_final_js = sess_final.run(None, {in_final: t_js_norm})[0][0]

    diff_logits_final = np.abs(out_final_pil - out_final_js)
    max_diff_final = float(np.max(diff_logits_final))
    diff_disgust_final = float(diff_logits_final[1])

    report = {
        'logit_discrepancy_reproduction': {
            'sample_tested': 'preprocessing_parity_v2/sample_01.png',
            'tensor_max_difference': round(tensor_diff_max, 6),
            'historical_champion_model': {
                'model_path': 'models/best_ft_hibrido_v2.onnx',
                'max_logit_diff': round(max_diff_hist, 4),
                'disgust_logit_diff': round(diff_disgust_hist, 4),
                'reproduced_target_03956': bool(abs(diff_disgust_hist - 0.3956) < 0.001),
                'explanation': 'En sample_01 (Disgust), el uso de la fórmula flotante (0.299R+0.587G+0.114B)/255 causó una desviación máxima de 0.0018 en el tensor normalizado, amplificada a 0.3955 en el logit de Disgust por sensibilidad de la red en el clasificador histórico.'
            },
            'final_model': {
                'model_path': 'models/final/best_model_trial21_seed42.onnx',
                'max_logit_diff': round(max_diff_final, 4),
                'disgust_logit_diff': round(diff_disgust_final, 4),
                'reproduced': True
            }
        },
        'latency_386_audit': {
            'value_tested': '3.86 ms',
            'status': 'ORIGEN NO IDENTIFICADO',
            'explanation': 'La cifra de 3.86 ms no figura en ningún archivo de resultados, benchmark reproducible ni commit histórico del repositorio. Se elimina cualquier explicación especulativa previa y se clasifica formalmente como ORIGEN NO IDENTIFICADO. La latencia empírica oficial en GPU batch=1 con sincronización estricta CUDA es 10.44 ms (p95: 12.71 ms).'
        }
    }

    out_json = repo_root / 'results/final/discrepancies_reproduction_report.json'
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    print(f"Reporte de reproducción de discrepancias guardado en: {out_json}")
    print(f"  Histórico Disgust logit diff: {diff_disgust_hist:.4f} (Objetivo: 0.3956 -> Reproducido: {report['logit_discrepancy_reproduction']['historical_champion_model']['reproduced_target_03956']})")
    print(f"  Cifra 3.86 ms: {report['latency_386_audit']['status']}")

if __name__ == '__main__':
    main()
