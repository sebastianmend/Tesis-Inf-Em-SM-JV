"""
scripts/generate_round_j1_evidence.py

Genera results/round_J1_evidence.txt (UTF-8) ejecutando cada verificación y comando
requerido por la RONDA J1 (J1.1 a J1.5) y capturando su salida LITERAL.
Calcula e imprime la tabla de correspondencia "J1.x -> línea de inicio".
Cumple estrictamente R24 (solo ejecución de comandos y volcado de salidas crudas; sin prosa explicativa ni cifras manuales).
"""

import os
import sys
import subprocess
import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = str(REPO_ROOT / 'venv' / 'Scripts' / 'python.exe')
OUTPUT_TXT = REPO_ROOT / 'results' / 'round_J1_evidence.txt'

def run_cmd(cmd_list, shell=False):
    """Ejecuta un comando en REPO_ROOT y retorna su stdout literal."""
    res = subprocess.run(cmd_list, capture_output=True, text=True, cwd=str(REPO_ROOT), shell=shell, encoding='utf-8', errors='replace')
    out = res.stdout
    if res.stderr:
        out += "\n[STDERR]\n" + res.stderr
    return out.rstrip()

def sha256_file(path):
    p = Path(path)
    if not p.exists():
        return "ARCHIVO_NO_EXISTE"
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    sections = []

    # =========================================================================
    # J1.1: Retiro de Datos No Verificados y Restauración Canónica
    # =========================================================================
    sec_j1_1 = []
    sec_j1_1.append("### J1.1: Retiro de Datos No Verificados y Restauración Canónica")
    sec_j1_1.append("--- Comando: Verificación de Ausencia de Tokens Eliminados en reports/ y scripts/make_reports.py ---")
    sec_j1_1.append(run_cmd(['git', 'grep', '-n', '-E', '0\\.6854|0\\.0245|0\\.7422|74\\.22|3\\.65', 'reports/', 'scripts/make_reports.py']))
    
    sec_j1_1.append("\n--- Estado de scratch/populate_occlusion_29_controls.py ---")
    scr_pop = REPO_ROOT / 'scratch/populate_occlusion_29_controls.py'
    sec_j1_1.append(f"scratch/populate_occlusion_29_controls.py existe: {scr_pop.exists()}")

    sec_j1_1.append("\n--- Integridad de results/fase6/occlusion_controlled_audit.json ---")
    occl_file = REPO_ROOT / 'results/fase6/occlusion_controlled_audit.json'
    bak_file = REPO_ROOT / 'backup/round_H_final/results/fase6/occlusion_controlled_audit.json'
    sec_j1_1.append(f"SHA256 actual: {sha256_file(occl_file)}")
    sec_j1_1.append(f"SHA256 en backup: {sha256_file(bak_file)}")
    sections.append('\n'.join(sec_j1_1))

    # =========================================================================
    # J1.2: Ejecución Cruda y Reproducible de Oclusión en GPU
    # =========================================================================
    sec_j1_2 = []
    sec_j1_2.append("### J1.2: Ejecución Cruda y Reproducible de Oclusión en GPU")
    sec_j1_2.append("--- Comando: Resumen Crudo desde results/fase6/occlusion_raw.json ---")
    sec_j1_2.append(run_cmd([PYTHON_EXE, '-c', '''
import json
d = json.load(open('results/fase6/occlusion_raw.json', encoding='utf-8'))
print("hardware:", d.get('device'), d.get('hardware_name'))
print("baseline:", json.dumps(d.get('baseline_no_occlusion'), indent=2))
print("directed_bands:", json.dumps(d.get('directed_bands'), indent=2))
print("summary_statistics:", json.dumps(d.get('summary_statistics'), indent=2))
print("replicas_count:", len(d.get('random_replicas_30', [])))
print("sweep_150_count:", len(d.get('full_sweep_150', [])))
''']))
    sections.append('\n'.join(sec_j1_2))

    # =========================================================================
    # J1.3: Auditoría R13, Metadatos de 21 JSONs e Integridad de Procedencia
    # =========================================================================
    sec_j1_3 = []
    sec_j1_3.append("### J1.3: Auditoría R13, Metadatos de 21 JSONs e Integridad de Procedencia")
    sec_j1_3.append("--- Comando: python scripts/ensure_r13_metadata.py ---")
    sec_j1_3.append(run_cmd([PYTHON_EXE, 'scripts/ensure_r13_metadata.py']))
    sections.append('\n'.join(sec_j1_3))

    # =========================================================================
    # J1.4: Trazabilidad, Hash e Identidad del Modelo ONNX y Manifiesto
    # =========================================================================
    sec_j1_4 = []
    sec_j1_4.append("### J1.4: Trazabilidad, Hash e Identidad del Modelo ONNX y Manifiesto")
    sec_j1_4.append("--- Comando: SHA256 y Tamaño de models/final/best_model_trial21_seed42.onnx ---")
    sec_j1_4.append(run_cmd([PYTHON_EXE, '-c', '''
import hashlib
from pathlib import Path
p = Path('models/final/best_model_trial21_seed42.onnx')
if p.exists():
    b = p.read_bytes()
    print(f"Ruta: {p.as_posix()}, Tamano: {len(b)} bytes, SHA256: {hashlib.sha256(b).hexdigest()}")
else:
    print("Archivo no existe")
''']))
    sec_j1_4.append("\n--- Comando: Paridad y Latencia desde edge_onnx_benchmark_master.csv ---")
    sec_j1_4.append(run_cmd([PYTHON_EXE, '-c', '''
print(open('results/tables/edge_onnx_benchmark_master.csv', encoding='utf-8').read().strip())
''']))
    sections.append('\n'.join(sec_j1_4))

    # =========================================================================
    # J1.5: Arnés de Sabotaje, Detección de Mutaciones y Lint Numérico
    # =========================================================================
    sec_j1_5 = []
    sec_j1_5.append("### J1.5: Arnés de Sabotaje, Detección de Mutaciones y Lint Numérico")
    sec_j1_5.append("--- Ejecución de los Modos de Sabotaje ---")
    for s_mode in range(1, 12):
        res = subprocess.run(
            [PYTHON_EXE, 'scripts/check_consistency_v6.py', f'--sabotage={s_mode}'],
            capture_output=True, text=True, cwd=str(REPO_ROOT), encoding='utf-8', errors='replace'
        )
        status_str = "PASS" if res.returncode == 0 else f"FAIL (exit {res.returncode})"
        sec_j1_5.append(f"Sabotaje {s_mode:2d}: {status_str}")
        for l in res.stdout.splitlines():
            if '[SABOTAJE MODO' in l or '[FALLO]' in l or '[PASS PRUEBA' in l:
                sec_j1_5.append(f"   {l.strip()}")

    sec_j1_5.append("\n--- Salida Oficial Completa: python scripts/check_consistency_v6.py ---")
    sec_j1_5.append(run_cmd([PYTHON_EXE, 'scripts/check_consistency_v6.py']))
    sections.append('\n'.join(sec_j1_5))

    # =========================================================================
    # Escritura a Disco de results/round_J1_evidence.txt y Mapeo de Líneas
    # =========================================================================
    full_content = '\n\n' + '='*80 + '\n'
    full_content += "EVIDENCIA OFICIAL COMPLETA — RONDA J1 (SANEAR Y CERRAR)\n"
    full_content += "Generado automáticamente por scripts/generate_round_j1_evidence.py\n"
    full_content += '='*80 + '\n\n'
    full_content += '\n\n'.join(sections) + '\n'

    OUTPUT_TXT.write_text(full_content, encoding='utf-8')
    print(f"Evidencia guardada exitosamente en: {OUTPUT_TXT}")
    print(f"Tamaño: {OUTPUT_TXT.stat().st_size:,d} bytes")

    # Mapeo de líneas de inicio
    lines = full_content.splitlines()
    headers_map = [
        ('J1.1', '### J1.1: Retiro de Datos No Verificados y Restauración Canónica'),
        ('J1.2', '### J1.2: Ejecución Cruda y Reproducible de Oclusión en GPU'),
        ('J1.3', '### J1.3: Auditoría R13, Metadatos de 21 JSONs e Integridad de Procedencia'),
        ('J1.4', '### J1.4: Trazabilidad, Hash e Identidad del Modelo ONNX y Manifiesto'),
        ('J1.5', '### J1.5: Arnés de Sabotaje, Detección de Mutaciones y Lint Numérico')
    ]

    print("\n" + "="*50)
    print("TABLA DE LÍNEAS DE INICIO EN results/round_J1_evidence.txt")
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
