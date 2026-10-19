"""
scripts/generate_backend_flips.py

Auditoría N3:
Compara las predicciones de PyTorch GPU TF32 guardadas contra el argmax de los logits ONNX.
Registra:
- Origen de 2584 y 3487 aciertos en PyTorch GPU TF32:
  * RAF-DB: results/final/final_model_preds_raf.npz (2584/3068 aciertos = 84.2243%)
  * FER-2013: results/final/final_model_preds_fer.npz (3487/7178 aciertos = 48.5790%)
- Logits ONNX:
  * RAF-DB: results/final/logits/hibrido_raf_logits.npy
  * FER-2013: results/final/logits/hibrido_fer_logits.npy
- Escribe results/final/backend_flips.json cumpliendo R13.
- Imprime la lista completa de discrepancias con margen top-2 de ONNX.
"""

import json
import hashlib
import datetime
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def analyze_flips(dataset_name, pt_npz_path, onnx_logits_path):
    pt_data = np.load(pt_npz_path)
    onnx_logits = np.load(onnx_logits_path)

    y_true = pt_data['y_true']
    y_pred_pt = pt_data['y_pred']
    y_pred_onnx = np.argmax(onnx_logits, axis=1)

    pt_hits = int(np.sum(y_true == y_pred_pt))
    onnx_hits = int(np.sum(y_true == y_pred_onnx))
    total = len(y_true)

    diff_indices = np.where(y_pred_pt != y_pred_onnx)[0]
    flips_list = []

    for idx in diff_indices:
        i = int(idx)
        c_true = int(y_true[i])
        c_pt = int(y_pred_pt[i])
        c_ox = int(y_pred_onnx[i])

        logits = onnx_logits[i]
        sorted_logits = np.sort(logits)[::-1]
        margin_top2 = float(sorted_logits[0] - sorted_logits[1])

        pt_correct = (c_true == c_pt)
        onnx_correct = (c_true == c_ox)

        if pt_correct and not onnx_correct:
            flip_type = "accuracy_flip_pt_correct_onnx_wrong"
        elif not pt_correct and onnx_correct:
            flip_type = "accuracy_flip_onnx_correct_pt_wrong"
        else:
            flip_type = "joint_error_divergent_prediction"

        flips_list.append({
            'index': i,
            'true_class_id': c_true,
            'true_class_name': CLASSES[c_true],
            'pred_pytorch_id': c_pt,
            'pred_pytorch_name': CLASSES[c_pt],
            'pred_onnx_id': c_ox,
            'pred_onnx_name': CLASSES[c_ox],
            'onnx_top2_margin': round(margin_top2, 6),
            'pt_correct': pt_correct,
            'onnx_correct': onnx_correct,
            'flip_type': flip_type
        })

    return {
        'total_samples': total,
        'pytorch_hits': pt_hits,
        'pytorch_accuracy_pct': round(pt_hits / total * 100.0, 4),
        'onnx_hits': onnx_hits,
        'onnx_accuracy_pct': round(onnx_hits / total * 100.0, 4),
        'total_discrepancies': len(flips_list),
        'flips': flips_list
    }

def main():
    raf_pt_path = REPO_ROOT / 'results/final/final_model_preds_raf.npz'
    fer_pt_path = REPO_ROOT / 'results/final/final_model_preds_fer.npz'
    raf_ox_path = REPO_ROOT / 'results/final/logits/hibrido_raf_logits.npy'
    fer_ox_path = REPO_ROOT / 'results/final/logits/hibrido_fer_logits.npy'

    input_files = [raf_pt_path, fer_pt_path, raf_ox_path, fer_ox_path]
    input_hashes = {str(p.relative_to(REPO_ROOT)).replace('\\', '/'): compute_sha256(p) for p in input_files}

    raf_res = analyze_flips("RAF-DB Test", raf_pt_path, raf_ox_path)
    fer_res = analyze_flips("FER-2013 Test", fer_pt_path, fer_ox_path)

    out_data = {
        'generated_by': 'scripts/generate_backend_flips.py',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'input_hashes': input_hashes,
        'backends': {
            'pytorch': 'PyTorch GPU TF32',
            'onnx': 'ONNX Runtime CPU FP32'
        },
        'raf_test': raf_res,
        'fer_test': fer_res
    }

    out_json_path = REPO_ROOT / 'results/final/backend_flips.json'
    out_json_path.write_text(json.dumps(out_data, indent=2), encoding='utf-8')

    print("=== REPORTE COMPLETO DE DISCREPANCIAS DE ARGMAX ENTRE BACKENDS ===")
    print(f"\nRAF-DB Test: {raf_res['pytorch_hits']}/{raf_res['total_samples']} ({raf_res['pytorch_accuracy_pct']}%) PyTorch vs {raf_res['onnx_hits']}/{raf_res['total_samples']} ({raf_res['onnx_accuracy_pct']}%) ONNX")
    print(f"Total discrepancias: {raf_res['total_discrepancies']}")
    for f in raf_res['flips']:
        print(f"  * idx={f['index']}: real={f['true_class_name']} ({f['true_class_id']}), PyTorch={f['pred_pytorch_name']} ({f['pred_pytorch_id']}), ONNX={f['pred_onnx_name']} ({f['pred_onnx_id']}), margen_onnx={f['onnx_top2_margin']:.6f}, tipo={f['flip_type']}")

    print(f"\nFER-2013 Test: {fer_res['pytorch_hits']}/{fer_res['total_samples']} ({fer_res['pytorch_accuracy_pct']}%) PyTorch vs {fer_res['onnx_hits']}/{fer_res['total_samples']} ({fer_res['onnx_accuracy_pct']}%) ONNX")
    print(f"Total discrepancias: {fer_res['total_discrepancies']}")
    for f in fer_res['flips']:
        print(f"  * idx={f['index']}: real={f['true_class_name']} ({f['true_class_id']}), PyTorch={f['pred_pytorch_name']} ({f['pred_pytorch_id']}), ONNX={f['pred_onnx_name']} ({f['pred_onnx_id']}), margen_onnx={f['onnx_top2_margin']:.6f}, tipo={f['flip_type']}")

    print(f"\nGuardado exitoso en {out_json_path}")

if __name__ == '__main__':
    main()
