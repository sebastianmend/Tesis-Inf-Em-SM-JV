"""
scripts/prepare_node_compat_inputs.py

Prepara los tensores normalizados y logits de referencia (Python ORT)
para las 100 primeras imágenes de prueba de RAF-DB Test, para alimentar
la auditoría de compatibilidad de onnxruntime-web (Bloque E7).
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort

def main():
    repo_root = Path(__file__).resolve().parent.parent
    test_dir = repo_root / 'data/RAF-DB/DATASET/test'
    img_paths = sorted(list(test_dir.glob('*/*.jpg')))[:100]

    onnx_path = repo_root / 'models/final/best_model_trial21_seed42.onnx'
    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    items = []
    print(f"Preparando tensores y logits para {len(img_paths)} imágenes...")

    for p in img_paths:
        img = Image.open(p).convert('RGB')
        img_224 = img.resize((224, 224), Image.Resampling.BILINEAR)

        arr = np.array(img_224, dtype=np.int32)
        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]
        # Fórmula entera PIL idéntica a JS
        gray_int = ((19595 * r + 38470 * g + 7471 * b + 32768) >> 16).astype(np.float32) / 255.0

        t3 = np.stack([gray_int]*3, axis=0) # [3, 224, 224]
        t_norm = (t3 - mean) / std

        # Logits de referencia con Python ORT
        inp_batch = t_norm[np.newaxis, ...].astype(np.float32)
        py_logits = session.run(None, {input_name: inp_batch})[0][0].tolist()

        items.append({
            'image_name': p.name,
            'python_logits': py_logits,
            'tensor_flat': t_norm.flatten().tolist()
        })

    out_p = repo_root / 'results/final/node_compat_100_inputs.json'
    with open(out_p, 'w', encoding='utf-8') as f:
        json.dump(items, f)

    print(f"Tensores y logits guardados exitosamente en: {out_p}")

if __name__ == '__main__':
    main()
