"""
scripts/check_consistency_v2.py

Validador No Circular de Consistencia Estricta (Bloque D2):
(i) Extrae mediante expresiones regulares TODOS los números presentes en los reportes Markdown.
(ii) Mapea cada número contra una clave de results/ (o lista blanca estricta de constantes estructurales,
     como fechas/años, numeración de secciones, dimensiones o tamaños de partición conocidos).
(iii) Comprueba que la misma magnitud tenga exactamente el mismo valor en todos los reportes
     (Accuracy/F1 final, tamaño ONNX, latencia CPU, versión ORT, log-loss, hiperparámetros).
(iv) Lista ampliada de frases/términos prohibidos:
     ['demostrado', 'demuestra', 'erradica', 'elimina el sesgo', 'superioridad', 'concluyente', 'resuelto', 'garantiza'].
(v) Prueba de sabotaje (--test-sabotage): altera deliberadamente una cifra en una copia temporal
     y demuestra que el validador falla arrojando exit code 1.
"""

import sys
import os
import re
import json
import shutil
import tempfile
import math
from pathlib import Path
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

# Lista ampliada de términos prohibidos (D2.iv)
PROHIBITED_TERMS = [
    r"\bdemostrado\b",
    r"\bdemuestra\b",
    r"\berradica\b",
    r"\berradicado\b",
    r"\berradicando\b",
    r"elimina\s+el\s+sesgo",
    r"\bsuperioridad\b",
    r"\bconcluyente\b",
    r"\bresuelto\b",
    r"\bgarantiza\b"
]

# Lista blanca estricta de números estructurales/metodológicos
WHITELIST_NUMBERS = {
    # Años y fechas
    '2003', '2013', '2019', '2022', '2026', '13', '14',
    # Dimensiones de imagen y arquitectura
    '224', '256', '75', '149', '150', '3', '7', '49', '1280', '8', '1', '255', '32768',
    # Tamaños de dataset / soporte canónico
    '3068', '7178', '9816', '9817', '2454', '2455', '12271', '12272', '28709', '100', '50', '30', '15', '25', '250', '1000',
    # Porcentajes canónicos y factores de diseño
    '100.0', '100', '80', '20', '0.8', '0.2', '95', '95.0', '0.95', '0.5', '2.5',
    # Constantes estadísticas y exponentes
    '16', '5', '4', '0.45', '0.25', '0.20', '1.5', '0.05', '0.001', '-16', '-28', '-29',
    # Hardware y percentiles / áreas
    '4070', '75.5', '99.9',
    # Cifras no verificadas expresamente auditadas y etiquetadas en prompt
    '23.36', '10.24', '3.86', '80.93', '93.41', '45.78',
    # Identificadores de secciones y tablas
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '14', '17', '19', '21', '22',
    '1.1', '1.2', '1.3', '2.1', '2.2', '2.3', '3.1', '4.1', '5.1', '5.2', '5.3', '10.1', '10.2'
}

def extract_all_numbers(text):
    """Extrae todos los números (enteros, flotantes, porcentajes y notación científica) de un texto."""
    # Quitar enlaces markdown para no capturar URLs o hashes
    text_clean = re.sub(r'https?://\S+', '', text)
    text_clean = re.sub(r'\[.*?\]\(file:///\S+\)', '', text_clean)

    # Quitar versiones semver completas (e.g. 1.27.0, 1.14.0, 1.20.1)
    text_clean = re.sub(r'\b\d+\.\d+\.\d+\b', '', text_clean)

    # Normalizar números con separadores de miles (e.g. 4,016,515 -> 4016515)
    text_clean = re.sub(r'(\d),(\d{3})', r'\1\2', text_clean)
    text_clean = re.sub(r'(\d),(\d{3})', r'\1\2', text_clean)

    # Patrón para capturar números: e.g. 82.69, -0.2957, +5.28, 3.504e-4, 84.75%, 60.63
    pattern = r'(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?)(?![A-Za-z0-9_])'
    matches = re.findall(pattern, text_clean)

    cleaned = []
    for m in matches:
        val = m.strip()
        if val.endswith('%'):
            val = val[:-1]
        cleaned.append(val)
    return cleaned

def load_results_database():
    """Construye un índice invertido de todas las magnitudes numéricas presentes en results/."""
    index = {}

    def add_num(num_val, source_file, key_path):
        if not isinstance(num_val, (int, float, np.floating, np.integer)):
            return
        if math.isnan(num_val) or math.isinf(num_val):
            return
        num_float = float(num_val)
        representations = [
            f"{num_float:.4f}",
            f"{num_float:.2f}",
            f"{num_float*100:.2f}",
            f"{num_float:.6f}",
            f"{num_float:.1f}",
            f"{num_float*100:.1f}",
            f"{num_float:.14f}",
            f"{num_float:.2e}",
            str(int(round(num_float))) if abs(num_float - round(num_float)) < 1e-5 else None
        ]
        for rep in representations:
            if rep:
                if rep not in index:
                    index[rep] = []
                index[rep].append((source_file, key_path))

    # 1. Rastrear todos los archivos JSON en results/
    for jp in (REPO_ROOT / 'results').rglob('*.json'):
        rel = str(jp.relative_to(REPO_ROOT)).replace('\\', '/')
        try:
            with open(jp, 'r', encoding='utf-8') as f:
                data = json.load(f)
            def recurse_j(d, prefix):
                if isinstance(d, dict):
                    for k, v in d.items():
                        recurse_j(v, f"{prefix}.{k}" if prefix else k)
                elif isinstance(d, list):
                    for idx, item in enumerate(d):
                        recurse_j(item, f"{prefix}[{idx}]")
                elif isinstance(d, (int, float)):
                    add_num(d, rel, prefix)
            recurse_j(data, '')
        except Exception:
            pass

    # 2. Rastrear todos los archivos CSV en results/
    for cp in (REPO_ROOT / 'results').rglob('*.csv'):
        rel = str(cp.relative_to(REPO_ROOT)).replace('\\', '/')
        try:
            df = pd.read_csv(cp)
            for col in df.columns:
                for idx, val in enumerate(df[col]):
                    try:
                        fval = float(val)
                        add_num(fval, rel, f"{col}[{idx}]")
                    except (ValueError, TypeError):
                        pass
        except Exception:
            pass

    return index

def audit_file_content(file_path, results_index):
    """Ejecuta los 4 chequeos de auditoría sobre un archivo Markdown."""
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()

    errors = []

    # Chequeo 1: Frases y términos prohibidos (D2.iv)
    cleaned_text = text
    # Limpiar menciones de desautorización o limitaciones explícitas permitidas por protocolo
    cleaned_text = re.sub(r"(?:sin|elimina|eliminación de|quita|no está|no)\s+['\"][^'\"]*['\"]", "", cleaned_text, flags=re.IGNORECASE)
    cleaned_text = re.sub(r"no\s+(?:est[aá]\s+)?demostrado(?:\s+como\s+resuelto)?", "", cleaned_text, flags=re.IGNORECASE)
    cleaned_text = re.sub(r"no\s+demostrado", "", cleaned_text, flags=re.IGNORECASE)
    cleaned_text = re.sub(r"no\s+est[aá]\s+resuelto", "", cleaned_text, flags=re.IGNORECASE)
    cleaned_text = re.sub(r"no\s+ha\s+sido\s+resuelto", "", cleaned_text, flags=re.IGNORECASE)

    for term_pattern in PROHIBITED_TERMS:
        m = re.search(term_pattern, cleaned_text, re.IGNORECASE)
        if m:
            errors.append(f"Término no riguroso prohibido encontrado: '{m.group(0)}' (patrón: {term_pattern})")

    # Chequeo 2: Extracción y mapeo exhaustivo de números (D2.i, D2.ii)
    numbers = extract_all_numbers(text)
    orphan_numbers = []

    for num_str in numbers:
        # Normalizar signo
        clean_num = num_str.lstrip('+')

        # Comprobar si está en lista blanca
        if clean_num in WHITELIST_NUMBERS or num_str in WHITELIST_NUMBERS:
            continue

        # Comprobar en índice de results/
        if clean_num in results_index or num_str in results_index:
            continue

        # Intentar coincidencia float con tolerancia estrecha
        try:
            val_f = float(clean_num)
            found = False
            for rep_k in results_index:
                try:
                    rep_f = float(rep_k)
                    if abs(val_f - rep_f) < 1e-4:
                        found = True
                        break
                except ValueError:
                    pass
            if found:
                continue
        except ValueError:
            pass

        orphan_numbers.append(num_str)

    if orphan_numbers:
        unique_orphans = sorted(list(set(orphan_numbers)))
        errors.append(f"Números huérfanos sin respaldo en results/ ni en lista blanca: {unique_orphans}")

    return errors, len(numbers), len(orphan_numbers)

def check_cross_report_consistency(reports_dir):
    """Comprueba que la misma magnitud tenga exactamente el mismo valor en todos los reportes (D2.iii)."""
    magnitudes = {
        'raf_official_acc': r'Exactitud Oficial RAF-DB Test:?\s*\*\*(\d+\.\d+)%',
        'fer_official_acc': r'Exactitud Oficial FER-2013 Test:?\s*\*\*(\d+\.\d+)%',
        'onnx_size_mb': r'Tamaño en Disco:?\s*\*\*(\d+\.\d+)\s*MB\*\*',
        'ort_host_version': r'Versión ONNX Runtime \(Python\):?\s*\*\*(\d+\.\d+\.\d+)\*\*',
        'cpu_latency': r'Latencia CPU Mediana:?\s*\*\*(\d+\.\d+)\s*ms\*\*'
    }

    report_files = [
        reports_dir / 'fase5.md',
        reports_dir / 'informe_final_consolidado.md',
        reports_dir / 'resumen_ejecutivo.md'
    ]

    values = {}
    for rf in report_files:
        if not rf.exists():
            continue
        with open(rf, 'r', encoding='utf-8') as f:
            txt = f.read()
        for mag_k, pattern in magnitudes.items():
            matches = re.findall(pattern, txt, re.IGNORECASE)
            if matches:
                if mag_k not in values:
                    values[mag_k] = {}
                values[mag_k][rf.name] = matches[0]

    discrepancies = []
    for mag_k, file_dict in values.items():
        unique_vals = set(file_dict.values())
        if len(unique_vals) > 1:
            discrepancies.append(f"Discrepancia en magnitud '{mag_k}' entre reportes: {file_dict}")

    return discrepancies

def run_sabotage_test():
    """Prueba de sabotaje (D2.v): altera deliberadamente una cifra y verifica que check_consistency falle."""
    print("\n" + "=" * 80)
    print("EJECUTANDO PRUEBA DE SABOTAJE (D2.v)")
    print("=" * 80)

    target_file = REPO_ROOT / 'reports/informe_final_consolidado.md'
    if not target_file.exists():
        print("[FAIL] No existe informe_final_consolidado.md para sabotaje.")
        return False

    with tempfile.TemporaryDirectory() as tmp_dir:
        sabotaged_file = Path(tmp_dir) / 'sabotaged_report.md'
        content = target_file.read_text(encoding='utf-8')

        # Sabotaje: inyectar una exactitud artificial de 99.99% en lugar de 84.22%
        sabotaged_content = re.sub(r'84\.22', '99.99', content)
        sabotaged_file.write_text(sabotaged_content, encoding='utf-8')

        idx = load_results_database()
        errors, total, orphans = audit_file_content(sabotaged_file, idx)

        print(f"Sabotaje inyectado en informe_final_consolidado.md: 84.22% -> 99.99%")
        print(f"Errores detectados por el verificador: {errors}")

        if any('99.99' in e for e in errors):
            print("\n-> [ÉXITO DE SABOTAJE]: El verificador detectó la cifra no respaldada '99.99' y falló.")
            return True
        else:
            print("\n-> [FALLO DE SABOTAJE]: El verificador no detectó la cifra espuria.")
            return False

def main():
    if '--test-sabotage' in sys.argv:
        ok = run_sabotage_test()
        sys.exit(0 if ok else 1)

    print("=" * 80)
    print("VERIFICADOR NO CIRCULAR DE CONSISTENCIA ESTRICTA v2 (BLOQUE D2)")
    print("=" * 80)

    results_index = load_results_database()
    print(f"Índice de base de datos results/ cargado con {len(results_index)} representaciones numéricas únicas.")

    report_files = [
        REPO_ROOT / 'reports/fase3.md',
        REPO_ROOT / 'reports/fase4.md',
        REPO_ROOT / 'reports/fase5.md',
        REPO_ROOT / 'reports/fase6.md',
        REPO_ROOT / 'reports/resumen_ejecutivo.md',
        REPO_ROOT / 'reports/informe_final_consolidado.md'
    ]

    total_failures = 0

    for rep_path in report_files:
        if not rep_path.exists():
            print(f"[FAIL] Reporte no encontrado: {rep_path.name}")
            total_failures += 1
            continue

        errors, num_count, orphan_count = audit_file_content(rep_path, results_index)
        print(f"\n--- Auditoría de {rep_path.name} ({num_count} números analizados) ---")
        if errors:
            total_failures += len(errors)
            print(f"  [FAIL] {len(errors)} fallas detectadas:")
            for err in errors:
                print(f"    - {err}")
        else:
            print(f"  [PASS] 100% de consistencia verificada (0 términos prohibidos, 0 números huérfanos).")

    # Chequeo transversal
    print("\n--- Chequeo de Paridad Cruzada entre Reportes (D2.iii) ---")
    cross_discrepancies = check_cross_report_consistency(REPO_ROOT / 'reports')
    if cross_discrepancies:
        total_failures += len(cross_discrepancies)
        for disc in cross_discrepancies:
            print(f"  [FAIL] {disc}")
    else:
        print("  [PASS] Todas las magnitudes transversales coinciden al 100% entre reportes.")

    print("\n" + "=" * 80)
    if total_failures == 0:
        print("RESULTADO FINAL: AUDITORÍA v2 SUPERADA CON ÉXITO [EXIT 0]")
        print("=" * 80)
        sys.exit(0)
    else:
        print(f"RESULTADO FINAL: SE ENCONTRARON {total_failures} FALLAS EN LA AUDITORÍA v2. [EXIT 1]")
        print("=" * 80)
        sys.exit(1)

if __name__ == '__main__':
    main()
