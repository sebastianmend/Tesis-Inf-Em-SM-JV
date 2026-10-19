"""
scripts/run_occlusion_k4.py

Ejecuta el protocolo riguroso de oclusión facial controlada (Ronda K - K4):
- Hardware: PyTorch GPU con TensorFloat-32 (TF32) estrictamente desactivado.
- Precarga íntegra de RAF-DB Test (N=3068) en RAM / GPU.
- Modo model.eval().
- Verificación de exactitud baseline sin oclusión idéntica a 2582/3068 aciertos (84.16%).
- Evaluación de las 3 bandas anatómicas dirigidas (Superior, Media, Inferior, ancho 224 px, alto 75 px).
- Evaluación de 30 réplicas aleatorias con semilla canónica 42: y_start = RandomState(42).randint(0, 150).
- Barrido completo de las 150 posiciones posibles y_start = 0..149.
- Salida íntegra guardada en results/fase6/occlusion_raw.json con metadatos R13 auto-sellados.
"""

import sys
import time
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Desactivar TF32 para reproducibilidad FP32 estricta (IEEE 754)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

from scripts.train_final_model import HybridFERModelV2

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def get_eval_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def evaluate_tensor(model, all_images, all_labels, batch_size=256):
    n_samples = len(all_images)
    all_preds = []
    
    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            bx = all_images[i:i+batch_size]
            out = model(bx)
            if hasattr(out, 'logits'):
                out = out.logits
            preds = out.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            
    y_pred = np.concatenate(all_preds)
    y_true = all_labels
    
    n_correct = int(np.sum(y_pred == y_true))
    acc = float(n_correct / n_samples)
    
    # Recall y conteos por clase
    disgust_mask = (y_true == 1)
    surprise_mask = (y_true == 6)
    
    disgust_recall = float(np.mean(y_pred[disgust_mask] == 1)) if np.sum(disgust_mask) > 0 else 0.0
    surprise_recall = float(np.mean(y_pred[surprise_mask] == 6)) if np.sum(surprise_mask) > 0 else 0.0
    
    disgust_pred_count = int(np.sum(y_pred == 1))
    surprise_pred_count = int(np.sum(y_pred == 6))
    
    disgust_ratio = float(disgust_pred_count / np.sum(disgust_mask)) if np.sum(disgust_mask) > 0 else 0.0
    surprise_ratio = float(surprise_pred_count / np.sum(surprise_mask)) if np.sum(surprise_mask) > 0 else 0.0
    
    return {
        'n_correct': n_correct,
        'total': n_samples,
        'accuracy': acc,
        'accuracy_pct': round(acc * 100.0, 4),
        'disgust_recall': round(disgust_recall, 4),
        'surprise_recall': round(surprise_recall, 4),
        'disgust_predicted_count': disgust_pred_count,
        'surprise_predicted_count': surprise_pred_count,
        'disgust_ratio': round(disgust_ratio, 4),
        'surprise_ratio': round(surprise_ratio, 4)
    }

def main():
    t_start = time.perf_counter()
    print("=" * 80)
    print("EJECUCIÓN RIGUROSA DE OCLUSIÓN FACIAL CONTROLADA (RONDA K - K4)")
    print("Hardware: PyTorch GPU (TF32 desactivado: allow_tf32=False)")
    print("=" * 80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo activo: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    # 1. Cargar modelo final
    model_path = REPO_ROOT / 'models/final/best_model_trial21_seed42.pth'
    assert model_path.exists(), f"No se encontró el modelo: {model_path}"
    model_sha = sha256_file(model_path)
    print(f"Modelo cargado: {model_path} (SHA256: {model_sha[:16]}...)")
    
    model = HybridFERModelV2(num_classes=7, dropout_p=0.355132).to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    
    # 2. Cargar conjunto de prueba completo RAF-DB Test en RAM / VRAM
    raf_test_dir = REPO_ROOT / 'data/RAF-DB/DATASET/test'
    test_ds = ImageFolder(root=str(raf_test_dir), transform=get_eval_transforms())
    assert len(test_ds) == 3068, f"RAF-DB Test debe tener 3068 imágenes, se encontraron {len(test_ds)}"
    
    loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    
    all_imgs = []
    all_lbls = []
    for x, y in loader:
        all_imgs.append(x)
        all_lbls.append(y.numpy())
        
    all_images_gpu = torch.cat(all_imgs, dim=0).to(device)
    all_labels_np = np.concatenate(all_lbls)
    print(f"Tensor precargado en VRAM: {all_images_gpu.shape} ({all_images_gpu.element_size() * all_images_gpu.nelement() / (1024**2):.1f} MB)")
    
    # 3. Verificación estricta de Línea Base Sin Oclusión (2582/3068)
    base_res = evaluate_tensor(model, all_images_gpu, all_labels_np)
    print(f"\n--- Verificación de Línea Base Sin Oclusión ---")
    print(f"Aciertos: {base_res['n_correct']}/{base_res['total']} ({base_res['accuracy_pct']}%)")
    assert base_res['n_correct'] == 2582, f"FALLO LÍNEA BASE: esperado 2582/3068 (84.16%), obtenido {base_res['n_correct']}"
    print("Línea base verificada con éxito: 2582/3068 (84.16%).")
    
    # Valor de relleno: promedio normalizado (cero tras Normalize)
    # Valor 0.0 en espacio normalizado representa el valor medio de imagen
    occlusion_fill_value = 0.0
    band_height = 75
    
    # 4. Evaluación de Bandas Anatómicas Dirigidas
    directed_configs = {
        'top': {'name': 'Tercio Superior [0, 75)', 'y_start': 0, 'y_end': 75},
        'middle': {'name': 'Tercio Medio [75, 150)', 'y_start': 75, 'y_end': 150},
        'bottom': {'name': 'Tercio Inferior [149, 224)', 'y_start': 149, 'y_end': 224}
    }
    
    directed_results = {}
    print("\n--- Evaluando Bandas Anatómicas Dirigidas ---")
    for b_key, b_cfg in directed_configs.items():
        y0, y1 = b_cfg['y_start'], b_cfg['y_end']
        masked_imgs = all_images_gpu.clone()
        masked_imgs[:, :, y0:y1, :] = occlusion_fill_value
        res = evaluate_tensor(model, masked_imgs, all_labels_np)
        directed_results[b_key] = {
            'label': b_cfg['name'],
            'y_start': y0,
            'y_end': y1,
            'band_height': y1 - y0,
            **res
        }
        print(f"  {b_cfg['name']:<30}: Acc = {res['accuracy_pct']}% | Disgust Rec = {res['disgust_recall']*100:.2f}% | Surprise Rec = {res['surprise_recall']*100:.2f}%")
        
    # 5. Evaluación de las 30 Réplicas Aleatorias (Semilla 42)
    rng_30 = np.random.RandomState(42)
    y_starts_30 = [int(rng_30.randint(0, 150)) for _ in range(30)]
    
    replicas_30_results = []
    print(f"\n--- Evaluando 30 Réplicas Aleatorias (Semilla 42) ---")
    for idx, y0 in enumerate(y_starts_30, 1):
        y1 = y0 + band_height
        masked_imgs = all_images_gpu.clone()
        masked_imgs[:, :, y0:y1, :] = occlusion_fill_value
        res = evaluate_tensor(model, masked_imgs, all_labels_np)
        replicas_30_results.append({
            'replica_index': idx,
            'y_start': y0,
            'y_end': y1,
            'band_height': band_height,
            **res
        })
        if idx <= 5 or idx >= 28 or y0 == 1 or y0 == 0:
            print(f"  Rep {idx:02d} (y={y0:3d}): Acc = {res['accuracy_pct']}% | Disgust = {res['disgust_recall']*100:.2f}% | Surprise = {res['surprise_recall']*100:.2f}%")
            
    # 6. Barrido Completo de 150 Posiciones (y_start = 0..149)
    print(f"\n--- Ejecutando Barrido Exhaustivo de 150 Posiciones (y_start = 0..149) ---")
    sweep_150_results = []
    t_sweep_start = time.perf_counter()
    for y0 in range(150):
        y1 = y0 + band_height
        masked_imgs = all_images_gpu.clone()
        masked_imgs[:, :, y0:y1, :] = occlusion_fill_value
        res = evaluate_tensor(model, masked_imgs, all_labels_np)
        sweep_150_results.append({
            'y_start': y0,
            'y_end': y1,
            'band_height': band_height,
            **res
        })
        if y0 % 25 == 0:
            print(f"  Progreso barrido: y={y0:3d}/150 [{time.perf_counter() - t_sweep_start:.1f}s]")
    t_sweep = time.perf_counter() - t_sweep_start
    print(f"Barrido de 150 posiciones completado en {t_sweep:.1f} segundos.")
    
    # 7. Métricas resumen dinámicas calculadas desde datos reales
    accs_30 = [r['accuracy'] for r in replicas_30_results]
    unique_positions = sorted(list(set(y_starts_30)))
    
    # Filtrado por solapamiento >= 90% con la banda superior [0, 75)
    # Una banda de 75 px solapa >= 90% (>= 67.5 px) con [0, 75) si y_start <= 7 (solapamiento = 75 - y_start >= 67.5)
    non_overlapping_30 = [r for r in replicas_30_results if r['y_start'] > 7]
    accs_filtered = [r['accuracy'] for r in non_overlapping_30]
    
    top_acc = directed_results['top']['accuracy']
    
    # Estadísticas 30 réplicas completas
    m_30 = float(np.mean(accs_30))
    s_30 = float(np.std(accs_30, ddof=1))
    z_30 = float((top_acc - m_30) / s_30) if s_30 > 0 else 0.0
    ties_30 = int(np.sum(np.isclose(accs_30, top_acc, atol=1e-5)))
    lower_30 = int(np.sum(np.array(accs_30) < top_acc - 1e-5))
    rank_pctl_30 = float(((lower_30 + 0.5 * ties_30) / len(accs_30)) * 100.0)
    
    # Estadísticas réplicas filtradas (sin solapamiento >= 90%)
    m_filt = float(np.mean(accs_filtered))
    s_filt = float(np.std(accs_filtered, ddof=1))
    z_filt = float((top_acc - m_filt) / s_filt) if s_filt > 0 else 0.0
    ties_filt = int(np.sum(np.isclose(accs_filtered, top_acc, atol=1e-5)))
    lower_filt = int(np.sum(np.array(accs_filtered) < top_acc - 1e-5))
    rank_pctl_filt = float(((lower_filt + 0.5 * ties_filt) / len(accs_filtered)) * 100.0)
    
    # Estadísticas del barrido de 150
    accs_150 = [r['accuracy'] for r in sweep_150_results]
    m_150 = float(np.mean(accs_150))
    s_150 = float(np.std(accs_150, ddof=1))
    
    # Estadísticas de Sorpresa y Asco en las 30 réplicas completas
    surs_30 = [r['surprise_recall'] for r in replicas_30_results]
    disgs_30 = [r['disgust_recall'] for r in replicas_30_results]
    m_sur_30 = float(np.mean(surs_30))
    s_sur_30 = float(np.std(surs_30, ddof=1))
    m_disg_30 = float(np.mean(disgs_30))
    s_disg_30 = float(np.std(disgs_30, ddof=1))
    bot_sur = directed_results['bottom']['surprise_recall']
    bot_disg = directed_results['bottom']['disgust_recall']
    z_bot_sur = float((bot_sur - m_sur_30) / s_sur_30) if s_sur_30 > 0 else 0.0
    z_bot_disg = float((bot_disg - m_disg_30) / s_disg_30) if s_disg_30 > 0 else 0.0

    summary_data = {
        'all_30_replicas': {
            'n': len(accs_30),
            'unique_positions_count': len(unique_positions),
            'unique_positions': unique_positions,
            'accuracy_mean': round(m_30, 6),
            'accuracy_std_ddof1': round(s_30, 6),
            'accuracy_min': round(float(np.min(accs_30)), 6),
            'accuracy_max': round(float(np.max(accs_30)), 6),
            'z_top_vs_control': round(z_30, 2),
            'rank_percentile_top': round(rank_pctl_30, 1),
            'ties_count': ties_30,
            'tie_replicas': [r['replica_index'] for r in replicas_30_results if np.isclose(r['accuracy'], top_acc, atol=1e-5)],
            'surprise_mean': round(m_sur_30, 6),
            'surprise_std_ddof1': round(s_sur_30, 6),
            'disgust_mean': round(m_disg_30, 6),
            'disgust_std_ddof1': round(s_disg_30, 6),
            'z_bottom_surprise': round(z_bot_sur, 2),
            'z_bottom_disgust': round(z_bot_disg, 2)
        },
        'filtered_replicas_excluding_overlap_ge_90pct': {
            'n': len(accs_filtered),
            'excluded_count': len(accs_30) - len(accs_filtered),
            'excluded_replicas': [r['replica_index'] for r in replicas_30_results if r['y_start'] <= 7],
            'accuracy_mean': round(m_filt, 6),
            'accuracy_std_ddof1': round(s_filt, 6),
            'accuracy_min': round(float(np.min(accs_filtered)), 6),
            'accuracy_max': round(float(np.max(accs_filtered)), 6),
            'z_top_vs_control': round(z_filt, 2),
            'rank_percentile_top': round(rank_pctl_filt, 1)
        },
        'full_sweep_150': {
            'n': len(accs_150),
            'accuracy_mean': round(m_150, 6),
            'accuracy_std_ddof1': round(s_150, 6),
            'accuracy_min': round(float(np.min(accs_150)), 6),
            'accuracy_max': round(float(np.max(accs_150)), 6)
        }
    }
    
    # 8. Consolidación de salida R13 sellada
    out_dict = {
        'protocol': 'Auditoría de oclusión facial controlada con datos crudos y barrido exhaustivo (Ronda K - K4)',
        'backend': 'pytorch_gpu_fp32',
        'device': str(device),
        'hardware_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        'tf32_disabled': True,
        'model_sha256': model_sha,
        'baseline_no_occlusion': base_res,
        'directed_bands': directed_results,
        'summary_statistics': summary_data,
        'random_replicas_30': replicas_30_results,
        'full_sweep_150': sweep_150_results,
        'generated_by': 'scripts/run_occlusion_k4.py',
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'input_hashes': {
            'models/final/best_model_trial21_seed42.pth': model_sha,
            'scripts/run_occlusion_k4.py': sha256_file(REPO_ROOT / 'scripts/run_occlusion_k4.py')
        }
    }
    
    out_file = REPO_ROOT / 'results/fase6/occlusion_raw.json'
    out_file.write_text(json.dumps(out_dict, indent=2), encoding='utf-8')
    print(f"\nResultados guardados exitosamente en: {out_file} ({out_file.stat().st_size:,d} bytes)")
    
    t_tot = time.perf_counter() - t_start
    print(f"Tiempo total de ejecución: {t_tot:.2f} segundos ({t_tot/60:.2f} minutos).")

if __name__ == '__main__':
    main()
