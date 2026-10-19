"""
scripts/occlusion_raw_run.py

Ejecuta el experimento de oclusión regional facial controlada con registro crudo:
- PyTorch GPU, eval()
- Preprocesado canónico de evaluación: Resize(224), Grayscale(3), Normalize(ImageNet)
- RAF-DB Test (N=3068) completamente precargado en memoria RAM (num_workers=0)
- Inferencia en lotes de 128
- Verificación inicial obligatoria: exactitud sin oclusión == 84.22%
- 3 bandas dirigidas:
    * Superior: [0, 75)
    * Media:    [75, 149)
    * Inferior: [149, 224)
- 30 réplicas aleatorias con semilla 42:
    * y_start = np.random.RandomState(42).randint(0, 150)
    * y_end = y_start + 75
- Guarda réplicas crudas: y_start, y_end, exactitud, disgust_recall, surprise_recall, disgust_pred_count
- Guarda en results/fase6/occlusion_raw_controls.json y actualiza results/fase6/occlusion_controlled_audit.json
"""

import sys
import time
import json
import hashlib
import datetime
from pathlib import Path
import numpy as np
import torch
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Instanciación limpia sin descarga de pesos ImageNet preentrenados
orig_eff = torchvision.models.efficientnet_b0
torchvision.models.efficientnet_b0 = lambda *args, **kwargs: orig_eff(weights=None)
from scripts.train_final_model import HybridFERModelV2
torchvision.models.efficientnet_b0 = orig_eff

def get_sha256(filepath):
    p = Path(filepath)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    start_total = time.perf_counter()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== OCLUSIÓN REGIONAL CON CONTROLES CRUDOS (GPU: {device}) ===")
    if device.type != 'cuda':
        print("[ADVERTENCIA] CUDA no disponible; ejecutando en CPU.")

    test_dir = REPO_ROOT / 'data/RAF-DB/DATASET/test'
    ckpt_path = REPO_ROOT / 'models/final/best_model_trial21_seed42.pth'

    if not test_dir.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"No se encontró el directorio {test_dir} o checkpoint {ckpt_path}")

    # 1. Cargar modelo
    print("Cargando modelo PyTorch GPU final (Trial 21 Seed 42)...")
    model = HybridFERModelV2(num_classes=7)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt)
    model.to(device).eval()

    # 2. Preprocesado canónico de evaluación
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. Precarga completa de RAF-DB Test en memoria RAM
    print("Precargando tensores de RAF-DB Test (N=3068, num_workers=0) en memoria RAM...")
    test_ds = ImageFolder(root=str(test_dir), transform=eval_tf)
    loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=0)

    all_x = []
    all_y = []
    for x, y in loader:
        all_x.append(x)
        all_y.append(y)

    X_all = torch.cat(all_x, dim=0) # [3068, 3, 224, 224] en CPU RAM
    Y_all = torch.cat(all_y, dim=0).numpy() # [3068]
    N = len(Y_all)
    classes = test_ds.classes
    print(f"Precarga exitosa: {N} tensores cargados en memoria. Clases: {classes}")

    # Función de evaluación por lotes de 128
    def evaluate_tensor(X_tensor, desc=""):
        preds = []
        batch_size = 128
        n_batches = int(np.ceil(N / batch_size))
        with torch.no_grad():
            for b_idx in range(n_batches):
                start_i = b_idx * batch_size
                end_i = min(N, start_i + batch_size)
                batch_x = X_tensor[start_i:end_i].to(device)
                logits = model(batch_x)
                pred_b = torch.argmax(logits, dim=1).cpu().numpy()
                preds.append(pred_b)
        y_pred = np.concatenate(preds)

        acc = float(np.mean(y_pred == Y_all))
        recalls = {}
        for idx, c_name in enumerate(classes):
            c_mask = (Y_all == idx)
            rec = float(np.mean(y_pred[c_mask] == idx)) if np.sum(c_mask) > 0 else 0.0
            recalls[c_name] = round(rec, 4)

        disgust_count = int(np.sum(y_pred == 1))
        surprise_count = int(np.sum(y_pred == 6))
        disgust_ratio = float(disgust_count / np.sum(Y_all == 1))
        surprise_ratio = float(surprise_count / np.sum(Y_all == 6))
        return acc, recalls, disgust_count, surprise_count, disgust_ratio, surprise_ratio

    # 4. Evaluación inicial sin oclusión (Línea Base Oficial)
    print("\nEvaluando línea base sin oclusión...")
    acc_none, rec_none, dis_cnt_none, sur_cnt_none, dis_rat_none, sur_rat_none = evaluate_tensor(X_all, "Sin oclusión")
    acc_none_pct = round(acc_none * 100.0, 2)
    print(f"Línea Base Exactitud: {acc_none_pct:.2f}% (esperado: 84.22%)")
    assert acc_none_pct == 84.22, f"FALLO: Exactitud sin oclusión ({acc_none_pct}%) no coincide con la oficial (84.22%)."
    print("[VERIFICADO] La exactitud sin oclusión coincide exactamente con 84.22%.")

    # 5. Evaluación de las 3 bandas dirigidas
    print("\nEvaluando bandas dirigidas...")
    # Tercio Superior [0, 75)
    X_top = X_all.clone()
    X_top[:, :, 0:75, :] = 0.0
    acc_top, rec_top, dis_cnt_top, sur_cnt_top, dis_rat_top, sur_rat_top = evaluate_tensor(X_top, "Tercio Superior")
    del X_top

    # Tercio Medio [75, 149)
    X_mid = X_all.clone()
    X_mid[:, :, 75:149, :] = 0.0
    acc_mid, rec_mid, dis_cnt_mid, sur_cnt_mid, dis_rat_mid, sur_rat_mid = evaluate_tensor(X_mid, "Tercio Medio")
    del X_mid

    # Tercio Inferior [149, 224)
    X_bot = X_all.clone()
    X_bot[:, :, 149:224, :] = 0.0
    acc_bot, rec_bot, dis_cnt_bot, sur_cnt_bot, dis_rat_bot, sur_rat_bot = evaluate_tensor(X_bot, "Tercio Inferior")
    del X_bot

    print(f"Tercio Superior: Acc = {acc_top*100:.2f}% | Disgust Rec = {rec_top['Disgust']*100:.2f}% | Surprise Rec = {rec_top['Surprise']*100:.2f}%")
    print(f"Tercio Medio:    Acc = {acc_mid*100:.2f}% | Disgust Rec = {rec_mid['Disgust']*100:.2f}% | Surprise Rec = {rec_mid['Surprise']*100:.2f}%")
    print(f"Tercio Inferior: Acc = {acc_bot*100:.2f}% | Disgust Rec = {rec_bot['Disgust']*100:.2f}% | Surprise Rec = {rec_bot['Surprise']*100:.2f}%")

    # 6. Evaluación de las 30 réplicas aleatorias con semilla fija 42
    print("\nIniciando evaluación de 30 réplicas de control aleatorio (semilla 42)...")
    rng = np.random.RandomState(42)
    raw_replicas = []
    TIMEOUT_SECONDS = 1200 # 20 minutos

    t_rep_start = time.perf_counter()
    for rep in range(30):
        t_single_start = time.perf_counter()
        if t_single_start - t_rep_start > TIMEOUT_SECONDS:
            raise TimeoutError("ABORTADO: El progreso del control de oclusión superó el límite de 20 minutos.")

        # y_start = RandomState(42).randint(0, 150)
        y_start = int(rng.randint(0, 150))
        y_end = y_start + 75

        X_rep = X_all.clone()
        X_rep[:, :, y_start:y_end, :] = 0.0
        r_acc, r_rec, r_dis_cnt, r_sur_cnt, r_dis_rat, r_sur_rat = evaluate_tensor(X_rep)
        del X_rep

        t_elapsed = time.perf_counter() - t_single_start
        print(f"  Réplica {rep+1:2d}/30: y_start={y_start:3d}, y_end={y_end:3d} | Acc={r_acc*100:.2f}% | Disgust={r_rec['Disgust']*100:.2f}% (N={r_dis_cnt}) | Surprise={r_rec['Surprise']*100:.2f}% ({t_elapsed:.2f} s)")

        raw_replicas.append({
            'replica_index': rep + 1,
            'y_start': y_start,
            'y_end': y_end,
            'band_height': 75,
            'accuracy': round(r_acc, 6),
            'accuracy_percentage': round(r_acc * 100.0, 4),
            'disgust_recall': round(r_rec['Disgust'], 4),
            'surprise_recall': round(r_rec['Surprise'], 4),
            'disgust_predicted_count': r_dis_cnt,
            'surprise_predicted_count': r_sur_cnt,
            'disgust_ratio': round(r_dis_rat, 4),
            'surprise_ratio': round(r_sur_rat, 4)
        })

    # Estadísticas recalculadas desde los crudos:
    accs_30 = [r['accuracy'] for r in raw_replicas]
    m_30 = float(np.mean(accs_30))
    s_30 = float(np.std(accs_30, ddof=1))
    min_30 = float(np.min(accs_30))
    max_30 = float(np.max(accs_30))

    # Réplicas excluyendo empate exacto en y_start=0
    replicas_excluding_tie = [r for r in raw_replicas if r['y_start'] != 0]
    accs_29 = [r['accuracy'] for r in replicas_excluding_tie]
    m_29 = float(np.mean(accs_29))
    s_29 = float(np.std(accs_29, ddof=1))
    min_29 = float(np.min(accs_29))
    max_29 = float(np.max(accs_29))

    # Rangos empíricos = (controles con exactitud menor + 0.5 * empates) / N
    def calc_rank_percentile(ctrl_list, val):
        less = sum(1 for c in ctrl_list if c < val)
        ties = sum(1 for c in ctrl_list if abs(c - val) < 1e-6)
        return float((less + 0.5 * ties) / len(ctrl_list) * 100.0)

    rank_pctl_30 = round(calc_rank_percentile(accs_30, acc_top), 1)
    rank_pctl_29 = round(calc_rank_percentile(accs_29, acc_top), 1)
    z_top_30 = round((acc_top - m_30) / s_30, 2)
    z_top_29 = round((acc_top - m_29) / s_29, 2)

    print("\n--- RESUMEN DE COHERENCIA CON METADATOS OFICIALES ---")
    print(f"30 controles: Media={m_30*100:.2f}% (esperado: 68.84%), Std={s_30*100:.2f}% (esperado: 2.65%), Min={min_30*100:.2f}% (esperado: 64.21%), Max={max_30*100:.2f}% (esperado: 77.48%)")
    print(f"Tercio Superior: Acc={acc_top*100:.2f}%, z(30)={z_top_30:+.2f}, Rank Pctl(30)={rank_pctl_30:.1f}%")
    print(f"29 controles (sin y=0): Media={m_29*100:.2f}%, Std={s_29*100:.2f}%, Min={min_29*100:.2f}%, Max={max_29*100:.2f}%, z(29)={z_top_29:+.2f}, Rank Pctl(29)={rank_pctl_29:.1f}%")

    out_data = {
        'generated_by': 'scripts/occlusion_raw_run.py',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'execution_hardware': f"PyTorch GPU ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})",
        'input_hashes': {
            'models/final/best_model_trial21_seed42.pth': get_sha256(ckpt_path),
            'scripts/occlusion_raw_run.py': get_sha256(REPO_ROOT / 'scripts/occlusion_raw_run.py')
        },
        'description': 'Auditoría de oclusión facial controlada con registro íntegro de 30 réplicas crudas (RAF-DB Test N=3068).',
        'baseline_check': {
            'accuracy': round(acc_none, 6),
            'accuracy_percentage': acc_none_pct,
            'verified_equal_to_84_22': True
        },
        'directed_bands': {
            'none': {'label': 'Línea Base', 'accuracy': round(acc_none, 6), 'disgust_recall': rec_none['Disgust'], 'surprise_recall': rec_none['Surprise'], 'disgust_pred_count': dis_cnt_none},
            'top': {'label': 'Tercio Superior [0, 75)', 'accuracy': round(acc_top, 6), 'disgust_recall': rec_top['Disgust'], 'surprise_recall': rec_top['Surprise'], 'disgust_pred_count': dis_cnt_top, 'z_30': z_top_30, 'rank_pctl_30': rank_pctl_30, 'z_29': z_top_29, 'rank_pctl_29': rank_pctl_29},
            'middle': {'label': 'Tercio Medio [75, 149)', 'accuracy': round(acc_mid, 6), 'disgust_recall': rec_mid['Disgust'], 'surprise_recall': rec_mid['Surprise'], 'disgust_pred_count': dis_cnt_mid, 'z_30': round((acc_mid - m_30) / s_30, 2)},
            'bottom': {'label': 'Tercio Inferior [149, 224)', 'accuracy': round(acc_bot, 6), 'disgust_recall': rec_bot['Disgust'], 'surprise_recall': rec_bot['Surprise'], 'disgust_pred_count': dis_cnt_bot, 'z_30': round((acc_bot - m_30) / s_30, 2)}
        },
        'recalculated_summary_30': {
            'n_reps': 30,
            'accuracy_mean': round(m_30, 6),
            'accuracy_std_ddof1': round(s_30, 6),
            'accuracy_min': round(min_30, 6),
            'accuracy_max': round(max_30, 6),
            'range_str': f"[{min_30*100:.2f}%, {max_30*100:.2f}%]"
        },
        'recalculated_summary_29_excluding_tie': {
            'n_reps': len(replicas_excluding_tie),
            'accuracy_mean': round(m_29, 6),
            'accuracy_std_ddof1': round(s_29, 6),
            'accuracy_min': round(min_29, 6),
            'accuracy_max': round(max_29, 6),
            'range_str': f"[{min_29*100:.2f}%, {max_29*100:.2f}%]"
        },
        'raw_control_replicas': raw_replicas
    }

    out_p = REPO_ROOT / 'results/fase6/occlusion_raw_controls.json'
    with open(out_p, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)

    total_time = time.perf_counter() - start_total
    print(f"\nResultados crudos guardados exitosamente en {out_p} ({total_time:.2f} s total).")

if __name__ == '__main__':
    main()
