"""
scripts/generate_round_i_evidence.py

Genera results/round_I_evidence.txt (UTF-8) ejecutando cada comando requerido por la
RONDA I (I1 a I8) y capturando su salida LITERAL bajo encabezados "### Ix: ...".
Calcula e imprime la tabla de correspondencia "Ix -> línea de inicio" para el reporte final.
Cumple estrictamente R24 (solo ejecución de comandos y salida cruda; sin prosa explicativa ni cifras manuales).
"""

import os
import sys
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = str(REPO_ROOT / 'venv' / 'Scripts' / 'python.exe')
OUTPUT_TXT = REPO_ROOT / 'results' / 'round_I_evidence.txt'

def run_cmd(cmd_list):
    """Ejecuta un comando en REPO_ROOT y retorna su stdout literal."""
    res = subprocess.run(cmd_list, capture_output=True, text=True, cwd=str(REPO_ROOT), encoding='utf-8', errors='replace')
    out = res.stdout
    if res.stderr:
        out += "\n[STDERR]\n" + res.stderr
    return out.rstrip()

def main():
    sections = []

    # =========================================================================
    # I1: Top-5 de la Fase 3 y Sabotaje 10
    # =========================================================================
    sec_i1 = []
    sec_i1.append("### I1: Top-5 de la Fase 3 y Sabotaje 10")
    sec_i1.append("--- Comando: python -c \"repr de las 5 filas de trials.csv por trial_number\" ---")
    sec_i1.append(run_cmd([PYTHON_EXE, '-c', '''
import pandas as pd
df = pd.read_csv('results/optuna_v2/trials.csv')
for tn in [21, 16, 22, 15, 19]:
    print(f"Trial {tn}:", repr(df[df['trial_number'] == tn].iloc[0].to_dict()))
''']))
    sec_i1.append("\n--- Comando: python scripts/check_consistency_v6.py --sabotage 10 ---")
    sec_i1.append(run_cmd([PYTHON_EXE, 'scripts/check_consistency_v6.py', '--sabotage', '10']))
    sec_i1.append("\n--- Comando: Verificación Val Acc Máx en trials.csv ---")
    sec_i1.append(run_cmd([PYTHON_EXE, '-c', '''
import pandas as pd
df = pd.read_csv('results/optuna_v2/trials.csv')
comp = df[df['state'] == 'COMPLETE']
exceeds = comp[comp['best_val_acc'] > comp['val_acc_max'] + 1e-6]
print(f"Total trials COMPLETE: {len(comp)}")
print(f"Trials con best_val_acc > val_acc_max: {len(exceeds)}")
''']))
    sections.append('\n'.join(sec_i1))

    # =========================================================================
    # I2: Rotulado de Backend y Grep de Ocurrencias
    # =========================================================================
    sec_i2 = []
    sec_i2.append("### I2: Rotulado de Backend y Grep de Ocurrencias")
    sec_i2.append("--- Comando: git diff --no-index backup/round_H_final/reports/informe_final_consolidado.md reports/informe_final_consolidado.md ---")
    sec_i2.append(run_cmd(['git', 'diff', '--no-index', 'backup/round_H_final/reports/informe_final_consolidado.md', 'reports/informe_final_consolidado.md']))
    sec_i2.append("\n--- Comando: grep -n de 84.22, 84.16, 48.58 y 48.57 en reports/*.md ---")
    sec_i2.append(run_cmd(['git', 'grep', '-n', '-E', '84\\.22|84\\.16|48\\.58|48\\.57', 'reports/']))
    sections.append('\n'.join(sec_i2))

    # =========================================================================
    # I3a: H1 — Parámetros T21, train_exact_trial21 y Origen de Cifras
    # =========================================================================
    sec_i3a = []
    sec_i3a.append("### I3a: H1 — Parámetros T21, train_exact_trial21 y Origen de Cifras")
    sec_i3a.append("--- Comando: repr() de la fila T21 de trials.csv ---")
    sec_i3a.append(run_cmd([PYTHON_EXE, '-c', '''
import pandas as pd
df = pd.read_csv('results/optuna_v2/trials.csv')
print(repr(df[df['trial_number'] == 21].iloc[0].to_dict()))
''']))
    sec_i3a.append("\n--- Comando: Hyperparameters de results/final/final_model_metrics.json ---")
    sec_i3a.append(run_cmd([PYTHON_EXE, '-c', '''
import json
d = json.load(open('results/final/final_model_metrics.json', encoding='utf-8'))
print(json.dumps(d['hyperparameters'], indent=2))
''']))
    sec_i3a.append("\n--- Comando: Argumentos Efectivos en scripts/train_exact_trial21.py ---")
    sec_i3a.append(run_cmd([PYTHON_EXE, '-c', '''
import re
code = open('scripts/train_exact_trial21.py', encoding='utf-8').read()
m = re.search(r'HYPERPARAMS\s*=\s*\{([^}]+)\}', code)
print(m.group(0) if m else "Block not found")
''']))
    sec_i3a.append("\n--- Comando: git grep -n 0.0637 ---")
    sec_i3a.append(run_cmd(['git', 'grep', '-n', '0.0637', '--', ':!*expected_tensors*', ':!data/*']))
    sections.append('\n'.join(sec_i3a))

    # =========================================================================
    # I3b: H3 — Validación Cruzada 5-Folds RAF y Reconciliación
    # =========================================================================
    sec_i3b = []
    sec_i3b.append("### I3b: H3 — Validación Cruzada 5-Folds RAF y Reconciliación")
    sec_i3b.append("--- Comando: Métricas RAF desde results/cv/test_metrics/cv_test_statistical_report.json ---")
    sec_i3b.append(run_cmd([PYTHON_EXE, '-c', '''
import json
d = json.load(open('results/cv/test_metrics/cv_test_statistical_report.json', encoding='utf-8'))
print(json.dumps(d['datasets']['raf_test']['metrics'], indent=2))
''']))
    sections.append('\n'.join(sec_i3b))

    # =========================================================================
    # I3c: H4 — McNemar y Bootstrap Pareado CNN vs Híbrido
    # =========================================================================
    sec_i3c = []
    sec_i3c.append("### I3c: H4 — McNemar y Bootstrap Pareado CNN vs Híbrido")
    sec_i3c.append("--- Comando: Comparación Estadística CNN vs Híbrido ---")
    sec_i3c.append(run_cmd([PYTHON_EXE, '-c', '''
import json
d = json.load(open('results/final/three_families_statistical_comparison.json', encoding='utf-8'))
print(json.dumps(d['statistical_comparisons'], indent=2))
print("Parity check:")
print(json.dumps(d.get('parity_check_pytorch_vs_onnx', {}), indent=2))
''']))
    sections.append('\n'.join(sec_i3c))

    # =========================================================================
    # I3d: H5 — Tabla de Backend / Batch y Análisis de Logits
    # =========================================================================
    sec_i3d = []
    sec_i3d.append("### I3d: H5 — Tabla de Backend / Batch y Análisis de Logits")
    sec_i3d.append("--- Comando: Discrepancias PyTorch vs ONNX desde results/fase6/discrepancy_8416_vs_8422.json ---")
    sec_i3d.append(run_cmd([PYTHON_EXE, '-c', '''
import json
d = json.load(open('results/fase6/discrepancy_8416_vs_8422.json', encoding='utf-8'))
print(json.dumps(d, indent=2))
''']))
    sections.append('\n'.join(sec_i3d))

    # =========================================================================
    # I3e: H6 — Auditoría de Oclusión, 29 Controles, Experimentos E1, E3 y Landmarks
    # =========================================================================
    sec_i3e = []
    sec_i3e.append("### I3e: H6 — Auditoría de Oclusión, 29 Controles, Experimentos E1, E3 y Landmarks")
    sec_i3e.append("--- Comando: Resumen de Oclusión desde results/fase6/occlusion_raw.json ---")
    sec_i3e.append(run_cmd([PYTHON_EXE, '-c', '''
import json
d = json.load(open('results/fase6/occlusion_raw.json', encoding='utf-8'))
print("directed_bands:", json.dumps(d['directed_bands'], indent=2))
print("summary_statistics:", json.dumps(d['summary_statistics'], indent=2))
''']))
    sec_i3e.append("\n--- Comando: Experimento E1 (Correlación w_surprise) ---")
    sec_i3e.append(run_cmd([PYTHON_EXE, '-c', '''
import json
d = json.load(open('results/fase6/e1_w_surprise_analysis.json', encoding='utf-8'))
print(json.dumps(d['correlations'], indent=2))
''']))
    sec_i3e.append("\n--- Comando: Experimento E3 (Logit Adjustment tau*) ---")
    sec_i3e.append(run_cmd([PYTHON_EXE, '-c', '''
import json
d = json.load(open('results/fase6/e3_logit_adjustment_results.json', encoding='utf-8'))
print("best_tau:", d.get('best_tau_calibrated_on_val'))
print("raf_test:", json.dumps(d['raf_test'], indent=2))
print("fer_test:", json.dumps(d['fer_test'], indent=2))
''']))
    sec_i3e.append("\n--- Comando: Landmarks MediaPipe FaceMesh ---")
    sec_i3e.append(run_cmd([PYTHON_EXE, '-c', '''
import json
d = json.load(open('results/fase6/landmarks_distribution_audit.json', encoding='utf-8'))
print("sampling:", json.dumps(d['sampling'], indent=2))
print("eyes_distribution:", json.dumps(d['eyes_distribution_by_third'], indent=2))
''']))
    sections.append('\n'.join(sec_i3e))

    # =========================================================================
    # I3f: H8 — Benchmarks Edge, Tamaños y SHA256 de Archivos ONNX
    # =========================================================================
    sec_i3f = []
    sec_i3f.append("### I3f: H8 — Benchmarks Edge, Tamaños y SHA256 de Archivos ONNX")
    sec_i3f.append("--- Comando: Contenido de results/tables/edge_onnx_benchmark_master.csv ---")
    sec_i3f.append(run_cmd([PYTHON_EXE, '-c', '''
open_f = open('results/tables/edge_onnx_benchmark_master.csv', encoding='utf-8')
print(open_f.read().strip())
''']))
    sec_i3f.append("\n--- Comando: SHA256 y Tamaños de Archivos ONNX en models/ ---")
    sec_i3f.append(run_cmd([PYTHON_EXE, '-c', '''
from pathlib import Path
import hashlib
for p in sorted(Path('models').rglob('*.onnx')):
    b = p.read_bytes()
    print(f"{p.as_posix()}: {len(b)} bytes, sha256={hashlib.sha256(b).hexdigest()}")
''']))
    sections.append('\n'.join(sec_i3f))

    # =========================================================================
    # I4: Procedencia de Metadatos R13 e Integridad SHA256 en Disco
    # =========================================================================
    sec_i4 = []
    sec_i4.append("### I4: Procedencia de Metadatos R13 e Integridad SHA256 en Disco")
    sec_i4.append("--- Comando: python scripts/ensure_r13_metadata.py ---")
    sec_i4.append(run_cmd([PYTHON_EXE, 'scripts/ensure_r13_metadata.py']))
    sections.append('\n'.join(sec_i4))

    # =========================================================================
    # I5: Prueba de Mutación Exhaustiva (4 Operadores)
    # =========================================================================
    sec_i5 = []
    sec_i5.append("### I5: Prueba de Mutación Exhaustiva (4 Operadores)")
    sec_i5.append("--- Comando: python scripts/check_consistency_v6.py --mutation-test ---")
    sec_i5.append(run_cmd([PYTHON_EXE, 'scripts/check_consistency_v6.py', '--mutation-test']))
    sections.append('\n'.join(sec_i5))

    # =========================================================================
    # I6: Auditoría de Diffs y Verificación de Líneas Base
    # =========================================================================
    sec_i6 = []
    sec_i6.append("### I6: Auditoría de Diffs y Verificación de Líneas Base")
    sec_i6.append("--- Comando: git diff --no-index --stat backup/round_G_final/reports reports ---")
    sec_i6.append(run_cmd(['git', 'diff', '--no-index', '--stat', 'backup/round_G_final/reports', 'reports']))
    sec_i6.append("\n--- Comando: SHA256 de backup/round_G_final/reports/fase3.md ---")
    sec_i6.append(run_cmd([PYTHON_EXE, '-c', '''
import hashlib
from pathlib import Path
p = Path('backup/round_G_final/reports/fase3.md')
if p.exists():
    print(p.as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
else:
    print('Archivo no existe')
''']))
    sec_i6.append("\n--- Comando: git diff --no-index backup/round_G_final/scripts/make_reports.py scripts/make_reports.py ---")
    sec_i6.append(run_cmd(['git', 'diff', '--no-index', 'backup/round_G_final/scripts/make_reports.py', 'scripts/make_reports.py']))
    sections.append('\n'.join(sec_i6))

    # =========================================================================
    # I7: Protocolo de Familias, Preprocesado y Corrección en CHANGELOG_numeros.md
    # =========================================================================
    sec_i7 = []
    sec_i7.append("### I7: Protocolo de Familias, Preprocesado y Corrección en CHANGELOG_numeros.md")
    sec_i7.append("--- Comando: Estado de familias en results/final/three_families_statistical_comparison.json ---")
    sec_i7.append(run_cmd([PYTHON_EXE, '-c', '''
import json
d = json.load(open('results/final/three_families_statistical_comparison.json', encoding='utf-8'))
for fam, f_data in d['families'].items():
    print(f"Familia {fam}: params={f_data['params']}, trainable_a={f_data['params_trainable_stage_a']}, backend={f_data.get('backend')}")
if 'MobileViT_RoundG_RGB' in d:
    print("MobileViT_RoundG_RGB status:", d['MobileViT_RoundG_RGB'].get('status'))
''']))
    sec_i7.append("\n--- Comando: Líneas 144-155 de reports/CHANGELOG_numeros.md ---")
    sec_i7.append(run_cmd([PYTHON_EXE, '-c', '''
lines = open('reports/CHANGELOG_numeros.md', encoding='utf-8').read().splitlines()[144:155]
print('\\n'.join(lines))
''']))
    sections.append('\n'.join(sec_i7))

    # =========================================================================
    # I8: Auditoría de Lenguaje R19 y Cobertura Verificada
    # =========================================================================
    sec_i8 = []
    sec_i8.append("### I8: Auditoría de Lenguaje R19 y Cobertura Verificada")
    sec_i8.append("--- Comando: Verificación de Términos Prohibidos en reports/*.md ---")
    sec_i8.append(run_cmd([PYTHON_EXE, '-c', '''
import glob, re
prohibited = ['verificada por el Verificador', 'definitiva', 'definitivas', 'definitivo', 'demostrando', 'demostrado', 'erradicado', 'demuestra']
found = []
for f in sorted(glob.glob('reports/*.md')):
    lines = open(f, encoding='utf-8').read().splitlines()
    for idx, l in enumerate(lines, 1):
        for p in prohibited:
            if re.search(r'\\b' + re.escape(p) + r'\\b', l, re.IGNORECASE):
                found.append(f"{f}:{idx}: '{p}'")
print(f"Total encontrados: {len(found)}")
for item in found:
    print(" ", item)
''']))
    sec_i8.append("\n--- Comando: python scripts/check_consistency_v6.py ---")
    sec_i8.append(run_cmd([PYTHON_EXE, 'scripts/check_consistency_v6.py']))
    sections.append('\n'.join(sec_i8))

    # =========================================================================
    # Escritura a Disco de results/round_I_evidence.txt y Mapeo de Líneas
    # =========================================================================
    full_content = '\n\n' + '='*80 + '\n'
    full_content += "EVIDENCIA OFICIAL COMPLETA — RONDA I (CIERRE DE EVIDENCIA)\n"
    full_content += "Generado automáticamente por scripts/generate_round_i_evidence.py\n"
    full_content += '='*80 + '\n\n'
    full_content += '\n\n'.join(sections) + '\n'

    OUTPUT_TXT.write_text(full_content, encoding='utf-8')
    print(f"Evidencia guardada exitosamente en: {OUTPUT_TXT}")
    print(f"Tamaño: {OUTPUT_TXT.stat().st_size:,d} bytes")

    # Mapeo de líneas de inicio
    lines = full_content.splitlines()
    headers_map = [
        ('I1', '### I1: Top-5 de la Fase 3 y Sabotaje 10'),
        ('I2', '### I2: Rotulado de Backend y Grep de Ocurrencias'),
        ('I3a', '### I3a: H1 — Parámetros T21, train_exact_trial21 y Origen de Cifras'),
        ('I3b', '### I3b: H3 — Validación Cruzada 5-Folds RAF y Reconciliación'),
        ('I3c', '### I3c: H4 — McNemar y Bootstrap Pareado CNN vs Híbrido'),
        ('I3d', '### I3d: H5 — Tabla de Backend / Batch y Análisis de Logits'),
        ('I3e', '### I3e: H6 — Auditoría de Oclusión, 29 Controles, Experimentos E1, E3 y Landmarks'),
        ('I3f', '### I3f: H8 — Benchmarks Edge, Tamaños y SHA256 de Archivos ONNX'),
        ('I4', '### I4: Procedencia de Metadatos R13 e Integridad SHA256 en Disco'),
        ('I5', '### I5: Prueba de Mutación Exhaustiva (4 Operadores)'),
        ('I6', '### I6: Auditoría de Diffs y Verificación de Líneas Base'),
        ('I7', '### I7: Protocolo de Familias, Preprocesado y Corrección en CHANGELOG_numeros.md'),
        ('I8', '### I8: Auditoría de Lenguaje R19 y Cobertura Verificada')
    ]

    print("\n" + "="*50)
    print("TABLA DE LÍNEAS DE INICIO EN results/round_I_evidence.txt")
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
