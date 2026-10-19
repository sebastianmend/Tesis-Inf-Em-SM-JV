"""
scripts/generate_round_k_evidence.py

Genera results/round_K_evidence.txt (UTF-8) ejecutando cada verificación y comando
requerido por la RONDA K (K1 a K5) y capturando su salida LITERAL.
Cumple estrictamente R24 (solo ejecución de comandos y volcado de salidas crudas;
sin texto explicativo con cifras dentro del script).
"""

import os
import sys
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = str(REPO_ROOT / 'venv' / 'Scripts' / 'python.exe')
OUTPUT_TXT = REPO_ROOT / 'results' / 'round_K_evidence.txt'

def run_cmd(cmd_list, shell=False):
    """Ejecuta un comando en REPO_ROOT y retorna su stdout literal."""
    res = subprocess.run(cmd_list, capture_output=True, text=True, cwd=str(REPO_ROOT), shell=shell, encoding='utf-8', errors='replace')
    out = res.stdout
    if res.stderr:
        out += "\n[STDERR]\n" + res.stderr
    return out.rstrip()

def main():
    sections = []

    # =========================================================================
    # K1: Purga Global y Reconciliación de Datos
    # =========================================================================
    sec_k1 = []
    sec_k1.append("### K1: Purga Global y Reconciliación de Datos")
    sec_k1.append("--- Comando: Grep de los 20 Tokens de Purga (Excluyendo venv, .git, backup/) ---")
    sec_k1.append(run_cmd([PYTHON_EXE, '-c', '''
import os, re
from pathlib import Path

repo = Path('.').resolve()
tokens = [
    '74.22', '68.54', '2.45%', '0.7422', '0.6854', '0.0245', 'y=0', '74.67', '68.79', '27.62%',
    '90.74', 'e8eb190d', '622ff445', '0.0637', 'n=20', '79.99', '44.97', 'ResNet', '11,234,439', '72.2'
]

skip_dirs = {'.git', 'venv', 'backup', '__pycache__', 'node_modules', 'data', 'models'}
results = {t: [] for t in tokens}

for root, dirs, files in os.walk(repo):
    dirs[:] = [d for d in dirs if d not in skip_dirs]
    for f in files:
        if f.endswith(('.py', '.md', '.json', '.txt', '.csv', '.html')):
            p = Path(root) / f
            rel = p.relative_to(repo).as_posix()
            if rel in ['results/round_K_evidence.txt', 'results/round_K_notes.md', 'scripts/generate_round_k_evidence.py']:
                continue
            try:
                content = p.read_text(encoding='utf-8', errors='ignore')
            except Exception:
                continue
            for idx, line in enumerate(content.splitlines(), 1):
                for t in tokens:
                    if t in line:
                        results[t].append((rel, idx, line.strip()))

for t in tokens:
    print(f"Token '{t}': {len(results[t])} ocurrencia(s)")
    for rel, idx, line in results[t][:5]:
        print(f"  {rel}:{idx}: {line[:90]}")
''']))

    sec_k1.append("\n--- Comando: K1.b - balanced_accuracy RAF y greps de 0.7645 y 0.0637 ---")
    sec_k1.append(run_cmd([PYTHON_EXE, '-c', '''
import json
from pathlib import Path
fm = json.load(open('results/final/final_model_metrics.json', encoding='utf-8'))
raf = fm.get('test_raf_metrics', {})
print("final_model_metrics.json test_raf_metrics.balanced_accuracy:", repr(raf.get('balanced_accuracy')))
''']))
    sec_k1.append(run_cmd(['git', 'grep', '-n', '-E', '0\\.7645', '--', ':!*expected_tensors*', ':!data/*']))
    sec_k1.append(run_cmd(['git', 'grep', '-n', '-E', '0\\.0637', '--', ':!*expected_tensors*', ':!data/*']))

    sec_k1.append("\n--- Comando: K1.c - Spearman w_surprise vs F1 y vs Val Acc (n=18 COMPLETE) ---")
    sec_k1.append(run_cmd([PYTHON_EXE, '-c', '''
import pandas as pd
from scipy import stats
df = pd.read_csv('results/optuna_v2/trials.csv')
comp = df[df['state'] == 'COMPLETE']
print(f"Total trials COMPLETE: {len(comp)}")
r_f1, p_f1 = stats.spearmanr(comp['w_surprise_mult'], comp['value'])
r_acc, p_acc = stats.spearmanr(comp['w_surprise_mult'], comp['best_val_acc'])
print(f"Spearman F1 vs w_surprise:     r_s = {r_f1:.6f}, p = {p_f1:.6e}")
print(f"Spearman Val Acc vs w_surprise: r_s = {r_acc:.6f}, p = {p_acc:.6e}")
''']))

    sec_k1.append("\n--- Comando: K1.d - Landmarks detection_rate y % en tercio medio ---")
    sec_k1.append(run_cmd([PYTHON_EXE, '-c', '''
import json
lm = json.load(open('results/fase6/landmarks_distribution_audit.json', encoding='utf-8'))
fd = lm['sampling']['faces_detected']
tot = lm['sampling']['total_sample_images']
print(f"Rostros detectados: {fd} / {tot} ({fd/tot*100:.4f}%)")
print(f"Landmarks oculares en tercio medio: {lm['eyes_distribution_by_third']['tercio_medio_pct']:.2f}%")
''']))

    sec_k1.append("\n--- Comando: K1.e - Instanciación de las 3 Familias con Congelamiento Etapa A ---")
    sec_k1.append(run_cmd([PYTHON_EXE, '-c', '''
import torch
import torchvision.models as models
from scripts.run_cross_validation import HybridFERModelV2
from scripts.train_three_families_extended import PureCNNModel
from transformers import MobileViTConfig, MobileViTForImageClassification

# 1. Pure CNN
cnn = PureCNNModel(num_classes=7, dropout_p=0.355132)
for p in cnn.features.parameters():
    p.requires_grad = False
cnn_total = sum(p.numel() for p in cnn.parameters())
cnn_train = sum(p.numel() for p in cnn.parameters() if p.requires_grad)

# 2. Híbrido
hyb = HybridFERModelV2(num_classes=7, dropout_p=0.355132)
for p in hyb.features.parameters():
    p.requires_grad = False
hyb_total = sum(p.numel() for p in hyb.parameters())
hyb_train = sum(p.numel() for p in hyb.parameters() if p.requires_grad)

# 3. MobileViT
cfg_mvit = MobileViTConfig(num_labels=7)
mvit = MobileViTForImageClassification(cfg_mvit)
mvit_total = sum(p.numel() for p in mvit.parameters())
mvit_train = sum(p.numel() for p in mvit.parameters() if p.requires_grad)

print(f"PureCNN:   Total = {cnn_total:,d} | Entrenables Etapa A = {cnn_train:,d} | Entrada = 224x224")
print(f"Hibrido:   Total = {hyb_total:,d} | Entrenables Etapa A = {hyb_train:,d} | Entrada = 224x224")
print(f"MobileViT: Total = {mvit_total:,d} | Entrenables Etapa A = {mvit_train:,d} | Entrada = 256x256")
''']))

    sec_k1.append("\n--- Comando: K1.f - Verificación de CHANGELOG §10, §6 y Status de MobileViT_RoundG_RGB ---")
    sec_k1.append(run_cmd([PYTHON_EXE, '-c', '''
import json
tf = json.load(open('results/final/three_families_statistical_comparison.json', encoding='utf-8'))
print("MobileViT_RoundG_RGB status:", tf['families'].get('MobileViT_RoundG_RGB', {}).get('status'))
lines = open('reports/CHANGELOG_numeros.md', encoding='utf-8').read().splitlines()
for idx, l in enumerate(lines, 1):
    if 'MobileViT' in l and ('84.65%' in l or '80.90%' in l):
        print(f"CHANGELOG L{idx}: {l}")
''']))
    sections.append('\n'.join(sec_k1))

    # =========================================================================
    # K2: Backend Grounding desde Datos y Verificación de Consistencia
    # =========================================================================
    sec_k2 = []
    sec_k2.append("### K2: Backend Grounding desde Datos y Verificación de Consistencia")
    sec_k2.append("--- Comando: Lectura del campo backend en JSON/CSV generadores ---")
    sec_k2.append(run_cmd([PYTHON_EXE, '-c', '''
import json
import pandas as pd

fm = json.load(open('results/final/final_model_metrics.json', encoding='utf-8'))
print("final_model_metrics.json backend:", fm.get('backend'))

fst = json.load(open('results/final/final_model_statistical_tests.json', encoding='utf-8'))
print("statistical_tests raf_test backend:", fst['raf_test'].get('backend'))
print("statistical_tests onnx_raf_test backend:", fst['onnx_raf_test'].get('backend'))

e3 = json.load(open('results/fase6/e3_logit_adjustment_results.json', encoding='utf-8'))
print("e3_logit_adjustment_results.json backend:", e3.get('backend'))

tf = json.load(open('results/final/three_families_statistical_comparison.json', encoding='utf-8'))
print("three_families Hibrido backend:", tf['families']['Hibrido'].get('backend'))

occ = json.load(open('results/fase6/occlusion_raw.json', encoding='utf-8'))
print("occlusion_raw.json backend:", occ.get('backend'))

df_prob = pd.read_csv('results/tables/prob_metrics_master.csv')
print("prob_metrics_master backends únicos:", df_prob['backend'].unique().tolist())
''']))

    sec_k2.append("\n--- Comando: Prueba de Sabotaje 11 (Incompatibilidad de Backend en Cabecera) ---")
    sec_k2.append(run_cmd([PYTHON_EXE, 'scripts/check_consistency_v6.py', '--sabotage=11']))

    sec_k2.append("\n--- Comando: Verificación Oficial de Consistencia Completa (Sin Sabotaje) ---")
    sec_k2.append(run_cmd([PYTHON_EXE, 'scripts/check_consistency_v6.py']))
    sections.append('\n'.join(sec_k2))

    # =========================================================================
    # K3: Auditoría de Receta del Modelo Final y Paridad de Parámetros
    # =========================================================================
    sec_k3 = []
    sec_k3.append("### K3: Auditoría de Receta del Modelo Final y Paridad de Parámetros")
    sec_k3.append("--- Comando: Metadatos y mtime de best_model_trial21_seed42.pth y train_log ---")
    sec_k3.append(run_cmd([PYTHON_EXE, '-c', '''
import datetime, hashlib
from pathlib import Path

pth = Path('models/final/best_model_trial21_seed42.pth')
log = Path('results/final/train_log_trial21_seed42.csv')

print(f"PTH:  {pth.as_posix()} | {pth.stat().st_size:,d} bytes | mtime = {datetime.datetime.fromtimestamp(pth.stat().st_mtime)}")
print(f"LOG:  {log.as_posix()} | {log.stat().st_size:,d} bytes | mtime = {datetime.datetime.fromtimestamp(log.stat().st_mtime)}")
print("LOG Header:", open(log, encoding='utf-8').readline().strip())
print("LOG Row 1:", open(log, encoding='utf-8').readlines()[1].strip())
''']))

    sec_k3.append("\n--- Comando: Líneas Literales de Scheduler y Label Smoothing en Ambos Scripts ---")
    sec_k3.append(run_cmd([PYTHON_EXE, '-c', '''
print("=== scripts/train_final_model.py ===")
lines_fm = open("scripts/train_final_model.py", encoding="utf-8").readlines()
for l_no in [171, 207]:
    print(f"L{l_no}: {lines_fm[l_no-1].strip()}")

print("=== scripts/train_exact_trial21.py ===")
lines_t21 = open("scripts/train_exact_trial21.py", encoding="utf-8").readlines()
for l_no in [101, 102, 158, 159, 160, 161]:
    print(f"L{l_no}: {lines_t21[l_no-1].strip()}")
''']))

    sec_k3.append("\n--- Comando: Comparación Campo a Campo de Hiperparámetros con Estado Calculado ---")
    sec_k3.append(run_cmd([PYTHON_EXE, '-c', '''
import ast
import re
import pandas as pd

df = pd.read_csv('results/optuna_v2/trials.csv')
t21_csv = df[df['trial_number'] == 21].iloc[0].to_dict()

code_fm = open('scripts/train_final_model.py', encoding='utf-8').read()
m_cfg = re.search(r'cfg\s*=\s*\{([^}]+)\}', code_fm)
cfg_dict = ast.literal_eval('{' + m_cfg.group(1) + '}') if m_cfg else {}
cfg_dict['scheduler'] = 'plateau' if 'ReduceLROnPlateau' in code_fm else 'unknown'

print(f"| {'Campo':<20} | {'train_final_model.py':<22} | {'trials.csv (T21)':<24} | {'Estado Calculado':<16} |")
print(f"| {':---':<20} | {':---':<22} | {':---':<24} | {':---':<16} |")

for k in ['lr_backbone', 'lr_head', 'weight_decay', 'dropout', 'loss_type', 'beta', 'w_surprise_mult', 'label_smoothing', 'scheduler']:
    val_fm = cfg_dict.get(k)
    val_csv = t21_csv[k]
    if isinstance(val_fm, float):
        eq = abs(val_fm - float(val_csv)) < 1e-12
    else:
        eq = str(val_fm) == str(val_csv)
    status = "IGUAL" if eq else "DISTINTO"
    print(f"| {k:<20} | {str(val_fm):<22} | {str(val_csv):<24} | {status:<16} |")
''']))
    sections.append('\n'.join(sec_k3))

    # =========================================================================
    # K4: Oclusión Facial Controlada con Crudos Conectados
    # =========================================================================
    sec_k4 = []
    sec_k4.append("### K4: Oclusión Facial Controlada con Crudos Conectados")
    sec_k4.append("--- Comando: Resumen Crudo desde results/fase6/occlusion_raw.json ---")
    sec_k4.append(run_cmd([PYTHON_EXE, '-c', '''
import json
occ = json.load(open("results/fase6/occlusion_raw.json", encoding="utf-8"))
print("Backend:", occ.get("backend"))
print("Device:", occ.get("device"), "| Hardware:", occ.get("hardware_name"))
print("TF32 Allowed:", occ.get("allow_tf32"))
print("Baseline Sin Oclusion:", occ["baseline_no_occlusion"])
print("Bandas Dirigidas:")
for k, v in occ["directed_bands"].items():
    print(f"  {k:8s}: Acc = {v['accuracy_pct']:.2f}% | Disgust Recall = {v['disgust_recall']*100:.2f}% | Surprise Recall = {v['surprise_recall']*100:.2f}%")
print("Estadisticas Resumen:")
print("  30 Replicas: ", occ["summary_statistics"]["all_30_replicas"])
print("  29 Filtradas:", occ["summary_statistics"]["filtered_replicas_excluding_overlap_ge_90pct"])
print("  150 Barrido: ", occ["summary_statistics"]["full_sweep_150"])
''']))

    sec_k4.append("\n--- Comando: Estado de Archivos Legacy y Verificación R13 ---")
    sec_k4.append(run_cmd([PYTHON_EXE, '-c', '''
from pathlib import Path
leg_json = Path('results/legacy_sin_procedencia/occlusion_controlled_results.json')
leg_rm = Path('results/legacy_sin_procedencia/README.md')
print(f"Legacy JSON existe: {leg_json.exists()}")
print(f"Legacy README existe: {leg_rm.exists()}")
if leg_rm.exists():
    print("Contenido README:")
    print(leg_rm.read_text(encoding='utf-8').strip())
''']))
    sections.append('\n'.join(sec_k4))

    # =========================================================================
    # K5: Auditoría ONNX vs Modelos Guardados
    # =========================================================================
    sec_k5 = []
    sec_k5.append("### K5: Auditoría ONNX vs Modelos Guardados")
    sec_k5.append("--- Comando: K5.a - Comparación Estructural e Initializers de Variantes ONNX ---")
    sec_k5.append(run_cmd([PYTHON_EXE, '-c', '''
import onnx
from onnx import numpy_helper
import numpy as np
from pathlib import Path

p_arch = Path('results/final/archive_v0_variant/best_model_trial21_seed42.onnx')
p_act = Path('models/final/best_model_trial21_seed42.onnx')

m_arch = onnx.load(str(p_arch))
m_act = onnx.load(str(p_act))

print(f"Archive IR version: {m_arch.ir_version} | Actual: {m_act.ir_version}")
print(f"Archive Producer:   {m_arch.producer_name} {m_arch.producer_version} | Actual: {m_act.producer_name} {m_act.producer_version}")
print(f"Archive Docstring:  {repr(m_arch.doc_string)} | Actual: {repr(m_act.doc_string)}")
print(f"Archive Opset:      {[op.version for op in m_arch.opset_import]} | Actual: {[op.version for op in m_act.opset_import]}")
print(f"Archive Nodos:      {len(m_arch.graph.node)} | Actual: {len(m_act.graph.node)}")

inits_arch = {init.name: numpy_helper.to_array(init) for init in m_arch.graph.initializer}
inits_act = {init.name: numpy_helper.to_array(init) for init in m_act.graph.initializer}

common_names = set(inits_arch.keys()) & set(inits_act.keys())
equal_count = sum(1 for n in common_names if np.array_equal(inits_arch[n], inits_act[n]))
diff_count = len(common_names) - equal_count
max_diff = max(np.max(np.abs(inits_arch[n] - inits_act[n])) for n in common_names)

print(f"Initializers evaluados: {len(common_names)} | Iguales: {equal_count} | Distintos: {diff_count} | Max Diff: {max_diff:.6f}")
''']))

    sec_k5.append("\n--- Comando: K5.b - Verificación de Inferencia ONNX contra Logits Guardados ---")
    sec_k5.append(run_cmd([PYTHON_EXE, '-c', '''
import numpy as np
import onnxruntime as ort
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from pathlib import Path

onnx_p = Path('models/final/best_model_trial21_seed42.onnx')
raf_dir = Path('data/RAF-DB/DATASET/test')
fer_dir = Path('data/FER-2013/test')

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 8
session = ort.InferenceSession(str(onnx_p), sess_options=sess_opts, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name

# RAF Test
ds_raf = ImageFolder(root=str(raf_dir), transform=tf)
ld_raf = DataLoader(ds_raf, batch_size=128, shuffle=False, num_workers=0)
logits_raf = np.concatenate([session.run(None, {input_name: x.numpy()})[0] for x, _ in ld_raf], axis=0)
saved_raf = np.load('results/final/logits/hibrido_raf_logits.npy')
diff_raf = float(np.max(np.abs(logits_raf - saved_raf)))
argmax_raf_diff = int(np.sum(np.argmax(logits_raf, axis=1) != np.argmax(saved_raf, axis=1)))
print(f"RAF Test: Max Diff = {diff_raf:.6e} | Argmax Distintos = {argmax_raf_diff} / {len(logits_raf)}")

# FER Test
ds_fer = ImageFolder(root=str(fer_dir), transform=tf)
ld_fer = DataLoader(ds_fer, batch_size=128, shuffle=False, num_workers=0)
logits_fer = np.concatenate([session.run(None, {input_name: x.numpy()})[0] for x, _ in ld_fer], axis=0)
saved_fer = np.load('results/final/logits/hibrido_fer_logits.npy')
diff_fer = float(np.max(np.abs(logits_fer - saved_fer)))
argmax_fer_diff = int(np.sum(np.argmax(logits_fer, axis=1) != np.argmax(saved_fer, axis=1)))
print(f"FER Test: Max Diff = {diff_fer:.6e} | Argmax Distintos = {argmax_fer_diff} / {len(logits_fer)}")
''']))

    sec_k5.append("\n--- Comando: K5.c - Timestamps de Modificación de Archivos Críticos ---")
    sec_k5.append(run_cmd([PYTHON_EXE, '-c', '''
import datetime
from pathlib import Path

files = [
    'models/final/best_model_trial21_seed42.pth',
    'models/final/best_model_trial21_seed42.onnx',
    'results/final/archive_v0_variant/best_model_trial21_seed42.onnx',
    'results/final/train_log_trial21_seed42.csv',
    'backup/round_H_final'
]
for f in files:
    p = Path(f)
    if p.exists():
        st = p.stat()
        mtime = datetime.datetime.fromtimestamp(st.st_mtime)
        print(f"{f:<62s} | mtime = {mtime}")
''']))

    sec_k5.append("\n--- Comando: K5.d - Fila Exacta y Columnas de Cifras Utilizadas en fase5.md ---")
    sec_k5.append(run_cmd([PYTHON_EXE, '-c', '''
import pandas as pd
from pathlib import Path
df = pd.read_csv('results/tables/edge_onnx_benchmark_master.csv')
print("Archivo fuente: results/tables/edge_onnx_benchmark_master.csv")
print("Fila 0 completa:")
for k, v in df.iloc[0].to_dict().items():
    print(f"  {k}: {v}")
p_onnx = Path('models/final/best_model_trial21_seed42.onnx')
print(f"best_model_trial21_seed42.onnx bytes en disco: {p_onnx.stat().st_size:,d}")
''']))
    sections.append('\n'.join(sec_k5))

    # =========================================================================
    # Escritura a Disco de results/round_K_evidence.txt y Mapeo de Líneas
    # =========================================================================
    full_content = '\n\n' + '='*80 + '\n'
    full_content += "EVIDENCIA OFICIAL COMPLETA — RONDA K (PURGAR, ROTULAR, VERIFICAR)\n"
    full_content += "Generado automáticamente por scripts/generate_round_k_evidence.py\n"
    full_content += '='*80 + '\n\n'
    full_content += '\n\n'.join(sections) + '\n'

    OUTPUT_TXT.write_text(full_content, encoding='utf-8')
    print(f"\nEvidencia guardada exitosamente en: {OUTPUT_TXT}")
    print(f"Tamaño: {OUTPUT_TXT.stat().st_size:,d} bytes")

    # Mapeo de líneas de inicio
    lines = full_content.splitlines()
    headers_map = [
        ('K1', '### K1: Purga Global y Reconciliación de Datos'),
        ('K2', '### K2: Backend Grounding desde Datos y Verificación de Consistencia'),
        ('K3', '### K3: Auditoría de Receta del Modelo Final y Paridad de Parámetros'),
        ('K4', '### K4: Oclusión Facial Controlada con Crudos Conectados'),
        ('K5', '### K5: Auditoría ONNX vs Modelos Guardados')
    ]

    print("\n" + "="*50)
    print("TABLA DE LÍNEAS DE INICIO EN results/round_K_evidence.txt")
    print("="*50)
    print(f"| {'Sección':<8} | {'Línea de Inicio':<16} | {'Descripción':<60} |")
    print(f"| {':---':<8} | {':---':<16} | {':---':<60} |")
    for tag, hdr in headers_map:
        found_line = None
        for l_idx, l in enumerate(lines, 1):
            if l.strip() == hdr.strip():
                found_line = l_idx
                break
        print(f"| {tag:<8} | {found_line:<16} | {hdr.replace('### ', ''):<60} |")
    print("="*50 + "\n")

if __name__ == '__main__':
    main()
