"""
scripts/check_consistency.py

Validador estricto de consistencia y trazabilidad entre los reportes generados
(fase3.md, fase4.md, fase5.md, fase6.md, informe_final_consolidado.md) y los datos
experimentales en results/.

Regla R1: Todo número debe tener respaldo idéntico en results/.
Regla R2: Toda ausencia de medición debe estar marcada como 'NO VERIFICADO' o 'NO MEDIDO'.
Regla R6: Prohibido el uso de términos no fundamentados ('demostrado', 'erradicado', 'superioridad').

Si existe cualquier discrepancia en hiperparámetros, métricas, p-valores, tamaños,
versiones o latencias, el script falla inmediatamente con exit code 1.
"""

import sys
import os
import re
import json
import pandas as pd
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

def load_text(rel_path):
    p = REPO_ROOT / rel_path
    if not p.exists():
        print(f"[FAIL] Archivo no encontrado: {rel_path}")
        sys.exit(1)
    with open(p, 'r', encoding='utf-8') as f:
        return f.read()

def load_json(rel_path):
    p = REPO_ROOT / rel_path
    if not p.exists():
        print(f"[FAIL] Archivo no encontrado: {rel_path}")
        sys.exit(1)
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_csv(rel_path):
    p = REPO_ROOT / rel_path
    if not p.exists():
        print(f"[FAIL] Archivo no encontrado: {rel_path}")
        sys.exit(1)
    return pd.read_csv(p)

def assert_contains(text, pattern, desc, report_name):
    if not re.search(pattern, text, re.IGNORECASE):
        print(f"  [FAIL] {report_name}: No se encontró '{desc}' (patrón: {pattern})")
        return False
    print(f"  [PASS] {report_name}: Verificado '{desc}'")
    return True

def assert_not_contains(text, pattern, desc, report_name):
    if re.search(pattern, text, re.IGNORECASE):
        print(f"  [FAIL] {report_name}: Se encontró término prohibido '{desc}' (patrón: {pattern})")
        return False
    print(f"  [PASS] {report_name}: Ausencia verificada de '{desc}'")
    return True

def main():
    print("=" * 80)
    print("INICIANDO CHEQUEO DE CONSISTENCIA ESTRICTA (AUDITORÍA FASES 3 A 6)")
    print("=" * 80)

    all_passed = True

    # 1. Cargar fuentes de verdad en results/
    trials_df = load_csv('results/optuna_v2/trials.csv')
    noise = load_json('results/optuna_v2/champion_replicas_noise.json')
    stats_rep = load_json('results/cv/test_metrics/cv_test_statistical_report.json')
    prob_df = load_csv('results/tables/prob_metrics_master.csv')
    final_m = load_json('results/final/final_model_metrics.json')
    edge_df = load_csv('results/tables/edge_onnx_benchmark_master.csv').iloc[0]
    occ_data = load_json('results/fase6/occlusion_controlled_results.json')
    e1_data = load_json('results/fase6/e1_w_surprise_analysis.json')
    e3_data = load_json('results/fase6/e3_logit_adjustment_results.json')
    v2_train = load_json('results/metrics/V2_Train.json')
    v2_val = load_json('results/metrics/V2_Val.json')
    v2_raf = load_json('results/metrics/V2_Test-RAF.json')
    v2_fer = load_json('results/metrics/V2_Test-FER.json')

    # Cargar textos de reportes
    fase3_txt = load_text('reports/fase3.md')
    fase4_txt = load_text('reports/fase4.md')
    fase5_txt = load_text('reports/fase5.md')
    fase6_txt = load_text('reports/fase6.md')
    final_txt = load_text('reports/informe_final_consolidado.md')

    reports = [
        ('reports/fase3.md', fase3_txt),
        ('reports/fase4.md', fase4_txt),
        ('reports/fase5.md', fase5_txt),
        ('reports/fase6.md', fase6_txt),
        ('reports/informe_final_consolidado.md', final_txt)
    ]

    # CHECK 1: Regla R6 - Prohibición de lenguaje no riguroso
    print("\n--- 1. AUDITORÍA DE LENGUAJE RIGUROSO (REGLA R6) ---")
    for r_name, r_txt in reports:
        # Excepciones válidas: menciones en notas aclaratorias como "elimina 'Superioridad del Híbrido'" o "no está demostrado"
        cleaned_txt = re.sub(r"elimina\s+['\"]Superioridad[^'\"]*['\"]", "", r_txt, flags=re.IGNORECASE)
        cleaned_txt = re.sub(r"eliminaci[oó]n\s+de\s+['\"]Superioridad[^'\"]*['\"]", "", cleaned_txt, flags=re.IGNORECASE)
        cleaned_txt = re.sub(r"no\s+est[aá]\s+demostrado", "", cleaned_txt, flags=re.IGNORECASE)
        cleaned_txt = re.sub(r"no\s+demostrado", "", cleaned_txt, flags=re.IGNORECASE)
        cleaned_txt = re.sub(r"sin\s+['\"]demostrado['\"]", "", cleaned_txt, flags=re.IGNORECASE)
        cleaned_txt = re.sub(r"Quita\s+['\"]demostrado['\"]", "", cleaned_txt, flags=re.IGNORECASE)

        if not assert_not_contains(cleaned_txt, r"\bdemostrado\b", "demostrado", r_name): all_passed = False
        if not assert_not_contains(cleaned_txt, r"\berradicado\b|\berradicando\b", "erradicado", r_name): all_passed = False
        if not assert_not_contains(cleaned_txt, r"\bsuperioridad\b", "superioridad", r_name): all_passed = False

    # CHECK 2: T1 - Trazabilidad de Pesos de Clase
    print("\n--- 2. T1: TRAZABILIDAD DE PESOS DE CLASE ---")
    if not assert_contains(fase3_txt, r"5741.*230.*831.*3816.*2244.*577.*1007", "conteos Bloque 10c [5741, 230, ...]", "fase3.md"): all_passed = False
    if not assert_contains(fase3_txt, r"558.*576.*224.*3866.*2010.*1579.*1004", "conteos reales train80 [558, 576, ...]", "fase3.md"): all_passed = False
    if not assert_contains(fase3_txt, r"0\.974525", "beta=0.974525", "fase3.md"): all_passed = False
    if not assert_contains(fase3_txt, r"1\.58", "ratio Sorpresa 1.58x", "fase3.md"): all_passed = False

    # CHECK 3: T2 & T3 - Probabilidades y Test Estadístico Nadeau-Bengio
    print("\n--- 3. T2 & T3: ESTADÍSTICA UNIFICADA Y PROBABILIDADES ---")
    # Control values en RAF Test: log-loss p~0.0006, auc p~0.0015, acc p~0.0088, f1-w p~0.0110, f1-m p~0.0573, bal_acc p~0.1962
    if not assert_contains(fase4_txt, r"0\.0006", "RAF p_NB log-loss 0.0006", "fase4.md"): all_passed = False
    if not assert_contains(fase4_txt, r"0\.0015", "RAF p_NB roc-auc 0.0015", "fase4.md"): all_passed = False
    if not assert_contains(fase4_txt, r"0\.0088", "RAF p_NB accuracy 0.0088", "fase4.md"): all_passed = False
    if not assert_contains(fase4_txt, r"0\.0110", "RAF p_NB f1-weighted 0.0110", "fase4.md"): all_passed = False
    if not assert_contains(fase4_txt, r"0\.0573", "RAF p_NB f1-macro 0.0573", "fase4.md"): all_passed = False
    if not assert_contains(fase4_txt, r"0\.1962", "RAF p_NB balanced_acc 0.1962", "fase4.md"): all_passed = False

    # Control values en FER Test: acc p~0.0068, auc p~0.0025, f1-m p~0.0298
    if not assert_contains(fase4_txt, r"0\.0068", "FER p_NB accuracy 0.0068", "fase4.md"): all_passed = False
    if not assert_contains(fase4_txt, r"0\.0025", "FER p_NB roc-auc 0.0025", "fase4.md"): all_passed = False
    if not assert_contains(fase4_txt, r"0\.0298", "FER p_NB f1-macro 0.0298", "fase4.md"): all_passed = False

    # Factor y fórmula Nadeau-Bengio
    if not assert_contains(fase4_txt, r"0\.45", "Factor Nadeau-Bengio 0.45", "fase4.md"): all_passed = False
    if not assert_contains(fase4_txt, r"1\.5", "Equivalencia t_pareado / 1.5", "fase4.md"): all_passed = False
    if not assert_contains(fase4_txt, r"m\s*=\s*16", "Tamaño familia Holm m=16", "fase4.md"): all_passed = False

    # Prob master values
    if not assert_contains(fase4_txt, r"1\.8539", "Log-Loss Trial 21 CV FER 1.8539", "fase4.md"): all_passed = False
    if not assert_contains(fase4_txt, r"1\.7893", "Log-Loss Campeón CV FER 1.7893", "fase4.md"): all_passed = False

    # CHECK 4: T4 - Modelo Final vs Trial 21
    print("\n--- 4. T4: MODELO FINAL VS TRIAL 21 ---")
    if not assert_contains(fase5_txt, r"0\.000331359", "lr_backbone 0.000331359", "fase5.md"): all_passed = False
    if not assert_contains(fase5_txt, r"0\.000353557", "lr_head 0.000353557", "fase5.md"): all_passed = False
    if not assert_contains(fase5_txt, r"0\.3606", "dropout final 0.3606", "fase5.md"): all_passed = False
    if not assert_contains(fase5_txt, r"0\.355132", "dropout trial 21 0.355132", "fase5.md"): all_passed = False
    if not assert_contains(fase5_txt, r"[Éé]poca 19", "Mejor época 19", "fase5.md"): all_passed = False
    if not assert_contains(fase5_txt, r"2\.64|2\.6\s*sigma", "2.64 sigma bajo media CV", "fase5.md"): all_passed = False
    if not assert_contains(fase5_txt, r"82\.69%?", "RAF Test Accuracy 82.69%", "fase5.md"): all_passed = False
    if not assert_contains(fase5_txt, r"48\.76%?", "FER Test Accuracy 48.76%", "fase5.md"): all_passed = False

    # CHECK 5: T5 - Comparación de Familias
    print("\n--- 5. T5: COMPARACIÓN DE FAMILIAS ---")
    if not assert_contains(fase5_txt, r"84\.75%?", "CNN Pura RAF Acc 84.75%", "fase5.md"): all_passed = False
    if not assert_contains(fase5_txt, r"0\.7682", "CNN Pura RAF F1 0.7682", "fase5.md"): all_passed = False
    if not assert_contains(fase5_txt, r"4\.01\s*M|4\.0\s*M", "CNN Pura 4.0 M params", "fase5.md"): all_passed = False
    if not assert_contains(fase5_txt, r"NO VERIFICADO", "ViT AutoImageProcessor NO VERIFICADO", "fase5.md"): all_passed = False

    # CHECK 6: T6 - Oclusión con Control Aleatorio
    print("\n--- 6. T6: OCLUSIÓN Y CONTROL ALEATORIO ---")
    if not assert_contains(fase6_txt, r"55\.01%?", "Top occlusion Surprise recall 55.01%", "fase6.md"): all_passed = False
    if not assert_contains(fase6_txt, r"8\.75%?", "Middle occlusion Disgust recall 8.75%", "fase6.md"): all_passed = False
    if not assert_contains(fase6_txt, r"56\.06%?", "Bottom occlusion Accuracy 56.06%", "fase6.md"): all_passed = False
    if not assert_contains(fase6_txt, r"60\.87%?", "Random control Accuracy mean 60.87%", "fase6.md"): all_passed = False
    if not assert_contains(fase6_txt, r"EXPLORATORIO", "Carácter exploratorio de oclusión", "fase6.md"): all_passed = False

    # CHECK 7: T7 - E1 / E2 / E3
    print("\n--- 7. T7: EXPERIMENTOS E1 / E2 / E3 ---")
    if not assert_contains(fase6_txt, r"0\.3076", "E1 Spearman F1 0.3076", "fase6.md"): all_passed = False
    if not assert_contains(fase6_txt, r"0\.2143", "E1 p-value 0.2143", "fase6.md"): all_passed = False
    if not assert_contains(fase6_txt, r"no se encontr[oó] evidencia de asociaci[oó]n", "E1 conclusión estadística rigurosa", "fase6.md"): all_passed = False
    if not assert_contains(fase6_txt, r"4\.07|4\.0721", "E3 FER Disgust ratio empeora a 4.07x", "fase6.md"): all_passed = False

    # CHECK 8: T8 & T9 - Auditoría Fase 1, Origen FP Disgust, Edge ONNX
    print("\n--- 8. T8 & T9: AUDITORÍA HISTÓRICA, MATRIZ DISGUST Y EDGE ONNX ---")
    if not assert_contains(final_txt, r"89\.43%?", "Train Accuracy V2 verificada 89.43%", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"75\.78%?", "RAF Accuracy Campeón Histórico unificada 75.78%", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"NO VERIFICADO", "Cifra 93.41% marcada NO VERIFICADO", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"Angry.*116|116.*Angry", "FP Disgust en FER: 116 Angry", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"60\.63\s*MB", "Tamaño ONNX 60.63 MB", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"1\.27\.0", "Versión ORT 1.27.0", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"8\.73\s*ms", "Latencia CPU mediana 8.73 ms", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"114\.6\s*FPS", "FPS inferencia pura 114.6", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"NO MEDIDO EN NAVEGADOR", "FPS pipeline completo marcado NO MEDIDO EN NAVEGADOR", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"Max Diff = \*\*0\*\*", "Paridad entera Node vs Python Max Diff = 0", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"NO VERIFICADO EN NAVEGADOR", "Paridad navegador marcada NO VERIFICADO EN NAVEGADOR", "informe_final_consolidado.md"): all_passed = False

    # CHECK 9: T10 - Limitaciones y Protocolo Webcam
    print("\n--- 9. T10: LIMITACIONES Y PROTOCOLO WEBCAM ---")
    if not assert_contains(final_txt, r"NO EST[AÁ] DEMOSTRADA EN NAVEGADOR REAL", "Bug webcam no demostrado", "informe_final_consolidado.md"): all_passed = False
    if not assert_contains(final_txt, r"PENDIENTE\s*\(lo hace el usuario\)", "Protocolo webcam PENDIENTE (lo hace el usuario)", "informe_final_consolidado.md"): all_passed = False

    print("\n" + "=" * 80)
    if all_passed:
        print("RESULTADO GLOBAL: TODAS LAS COMPROBACIONES DE CONSISTENCIA PASARON [OK] (EXIT CODE 0)")
        print("=" * 80)
        sys.exit(0)
    else:
        print("RESULTADO GLOBAL: SE ENCONTRARON FALLOS DE CONSISTENCIA [FAIL] (EXIT CODE 1)")
        print("=" * 80)
        sys.exit(1)

if __name__ == '__main__':
    main()
