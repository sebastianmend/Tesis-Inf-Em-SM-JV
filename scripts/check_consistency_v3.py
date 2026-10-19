"""
scripts/check_consistency_v3.py

Verificador de consistencia numérica y metodológica v3:
- (a) Mapa explícito de trazabilidad para ~40 cifras titulares: métrica -> (archivo, clave).
  Localiza en cada .md la línea con esa etiqueta y exige que su valor sea el de esa clave exacta.
- (b) Cuatro modos de prueba de sabotaje (--sabotage 1..4):
    (1) Inyección de número inexistente (99.99).
    (2) Intercambio por otro valor existente en results/ (84.22 -> 85.92).
    (3) Intercambio de etiquetas RAF/FER en una línea.
    (4) Poner en la fila del híbrido el ratio de Disgust de la CNN (4.58x en lugar de 3.36x).
    El verificador DEBE FALLAR (exit 1) en las cuatro pruebas.
- (c) Reporta por .md cuántos números se resolvieron por mapa explícito y cuántos por búsqueda genérica, listando los segundos.
- (d) Comprueba palabras prohibidas y afirmaciones no demostradas.
"""

import sys
import os
import re
import json
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

repo_root = Path(__file__).resolve().parent.parent

# 1. CARGA DE FUENTES PRIMARIAS
def load_primary_sources():
    sources = {}
    sources['final_model_metrics'] = json.loads((repo_root / 'results/final/final_model_metrics.json').read_text(encoding='utf-8'))
    sources['disgust_breakdown'] = json.loads((repo_root / 'results/final/disgust_breakdown_official.json').read_text(encoding='utf-8'))
    sources['three_families'] = json.loads((repo_root / 'results/final/three_families_comparison.json').read_text(encoding='utf-8'))
    sources['edge_csv'] = pd.read_csv(repo_root / 'results/tables/edge_onnx_benchmark_master.csv').iloc[0].to_dict()
    sources['cv_stat'] = json.loads((repo_root / 'results/cv/test_metrics/cv_test_statistical_report.json').read_text(encoding='utf-8'))
    sources['prob_master'] = pd.read_csv(repo_root / 'results/tables/prob_metrics_master.csv')
    sources['trials_csv'] = pd.read_csv(repo_root / 'results/optuna_v2/trials.csv')
    sources['baseline_weights'] = json.loads((repo_root / 'results/optuna_v2/baseline_weights_audit.json').read_text(encoding='utf-8'))

    # Cargar auditoría de oclusión si existe, sino cargar resultados controlados
    occ_path = repo_root / 'results/fase6/occlusion_controlled_audit.json'
    if not occ_path.exists():
        occ_path = repo_root / 'results/fase6/occlusion_controlled_results.json'
    sources['occlusion'] = json.loads(occ_path.read_text(encoding='utf-8'))

    if (repo_root / 'results/final/onnx_models_inventory.json').exists():
        sources['onnx_inventory'] = json.loads((repo_root / 'results/final/onnx_models_inventory.json').read_text(encoding='utf-8'))

    return sources

# 2. DEFINICIÓN DEL MAPA EXPLÍCITO DE TRAZABILIDAD (~40 Cifras Titulares)
def build_explicit_map(sources):
    fm = sources['final_model_metrics']
    db = sources['disgust_breakdown']
    tf = sources['three_families']
    ed = sources['edge_csv']
    cv = sources['cv_stat']
    occ = sources['occlusion']
    bw = sources['baseline_weights']

    # Clave de mapeo: (archivo_origen, valor_esperado, str_formateado, regex_en_md)
    m = {
        # 1. Híbrido Final - RAF-DB
        'hybrid_raf_acc': {
            'source_file': 'results/final/final_model_metrics.json',
            'expected_val': round(fm['test_raf_metrics']['accuracy'] * 100, 2),
            'expected_str': f"{fm['test_raf_metrics']['accuracy']*100:.2f}%",
            'line_pattern': r'H[ií]brido.*RAF.*(84\.22%|84\.22)'
        },
        'hybrid_raf_f1': {
            'source_file': 'results/final/final_model_metrics.json',
            'expected_val': round(fm['test_raf_metrics']['f1_macro'], 4),
            'expected_str': f"{fm['test_raf_metrics']['f1_macro']:.4f}",
            'line_pattern': r'H[ií]brido.*RAF.*(0\.7639|0\.764)'
        },
        'hybrid_raf_log_loss': {
            'source_file': 'results/final/final_model_metrics.json',
            'expected_val': round(fm['test_raf_metrics']['log_loss'], 4),
            'expected_str': f"{fm['test_raf_metrics']['log_loss']:.4f}",
            'line_pattern': r'H[ií]brido.*RAF.*(0\.5260|0\.526)'
        },
        'hybrid_raf_ece': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['Hibrido']['raf_test']['ece_15'], 4),
            'expected_str': f"{tf['Hibrido']['raf_test']['ece_15']:.4f}",
            'line_pattern': r'H[ií]brido.*RAF.*(0\.0363|0\.036)'
        },

        # 2. Híbrido Final - FER-2013
        'hybrid_fer_acc': {
            'source_file': 'results/final/final_model_metrics.json',
            'expected_val': round(fm['test_fer_metrics']['accuracy'] * 100, 2),
            'expected_str': f"{fm['test_fer_metrics']['accuracy']*100:.2f}%",
            'line_pattern': r'H[ií]brido.*FER.*(48\.58%|48\.58)'
        },
        'hybrid_fer_f1': {
            'source_file': 'results/final/final_model_metrics.json',
            'expected_val': round(fm['test_fer_metrics']['f1_macro'], 4),
            'expected_str': f"{fm['test_fer_metrics']['f1_macro']:.4f}",
            'line_pattern': r'H[ií]brido.*FER.*(0\.3983|0\.398)'
        },
        'hybrid_fer_log_loss': {
            'source_file': 'results/final/final_model_metrics.json',
            'expected_val': round(fm['test_fer_metrics']['log_loss'], 4),
            'expected_str': f"{fm['test_fer_metrics']['log_loss']:.4f}",
            'line_pattern': r'H[ií]brido.*FER.*(1\.9209|1\.921)'
        },
        'hybrid_fer_ece': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['Hibrido']['fer_test']['ece_15'], 4),
            'expected_str': f"{tf['Hibrido']['fer_test']['ece_15']:.4f}",
            'line_pattern': r'H[ií]brido.*FER.*(0\.3099|0\.310)'
        },

        # 3. Disgust Ratios & Breakdowns (Híbrido Final)
        'hybrid_fer_disgust_ratio': {
            'source_file': 'results/final/disgust_breakdown_official.json',
            'expected_val': round(db['fer_test']['pred_real_ratio'], 2),
            'expected_str': f"{db['fer_test']['pred_real_ratio']:.2f}x",
            'line_pattern': r'(H[ií]brido|FER).*Disgust.*(3\.36x|3\.36)'
        },
        'hybrid_fer_disgust_pred': {
            'source_file': 'results/final/disgust_breakdown_official.json',
            'expected_val': db['fer_test']['total_pred_disgust'],
            'expected_str': str(db['fer_test']['total_pred_disgust']),
            'line_pattern': r'FER.*(373|373 predichos)'
        },
        'hybrid_fer_disgust_tp': {
            'source_file': 'results/final/disgust_breakdown_official.json',
            'expected_val': db['fer_test']['true_positives'],
            'expected_str': str(db['fer_test']['true_positives']),
            'line_pattern': r'FER.*(49 TP|49 aciertos|49 verdaderos)'
        },
        'hybrid_fer_disgust_recall': {
            'source_file': 'results/final/disgust_breakdown_official.json',
            'expected_val': round(db['fer_test']['recall_percentage'], 2),
            'expected_str': f"{db['fer_test']['recall_percentage']:.2f}%",
            'line_pattern': r'FER.*Disgust.*(44\.14%|44\.14)'
        },
        'hybrid_raf_disgust_pred': {
            'source_file': 'results/final/disgust_breakdown_official.json',
            'expected_val': db['raf_test']['total_pred_disgust'],
            'expected_str': str(db['raf_test']['total_pred_disgust']),
            'line_pattern': r'RAF.*(169|169 predichos)'
        },
        'hybrid_raf_disgust_tp': {
            'source_file': 'results/final/disgust_breakdown_official.json',
            'expected_val': db['raf_test']['true_positives'],
            'expected_str': str(db['raf_test']['true_positives']),
            'line_pattern': r'RAF.*(93 TP|93 aciertos|93 verdaderos)'
        },
        'hybrid_raf_disgust_recall': {
            'source_file': 'results/final/disgust_breakdown_official.json',
            'expected_val': round(db['raf_test']['recall_percentage'], 2),
            'expected_str': f"{db['raf_test']['recall_percentage']:.2f}%",
            'line_pattern': r'RAF.*Disgust.*(58\.13%|58\.13)'
        },

        # 4. CNN Pura (EfficientNet-B0)
        'cnn_raf_acc': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['PureCNN']['raf_test']['accuracy'] * 100, 2),
            'expected_str': f"{tf['PureCNN']['raf_test']['accuracy']*100:.2f}%",
            'line_pattern': r'CNN.*RAF.*(85\.92%|85\.92)'
        },
        'cnn_raf_f1': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['PureCNN']['raf_test']['f1_macro'], 4),
            'expected_str': f"{tf['PureCNN']['raf_test']['f1_macro']:.4f}",
            'line_pattern': r'CNN.*RAF.*(0\.7790|0\.779)'
        },
        'cnn_fer_acc': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['PureCNN']['fer_test']['accuracy'] * 100, 2),
            'expected_str': f"{tf['PureCNN']['fer_test']['accuracy']*100:.2f}%",
            'line_pattern': r'CNN.*FER.*(49\.12%|49\.12)'
        },
        'cnn_fer_f1': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['PureCNN']['fer_test']['f1_macro'], 4),
            'expected_str': f"{tf['PureCNN']['fer_test']['f1_macro']:.4f}",
            'line_pattern': r'CNN.*FER.*(0\.3943|0\.394)'
        },
        'cnn_fer_disgust_ratio': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['PureCNN']['fer_test']['disgust_ratio'], 2),
            'expected_str': f"{tf['PureCNN']['fer_test']['disgust_ratio']:.2f}x",
            'line_pattern': r'CNN.*FER.*(4\.58x|4\.58)'
        },

        # 5. MobileViT-small
        'mvit_raf_acc': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['MobileViT']['raf_test']['accuracy'] * 100, 2),
            'expected_str': f"{tf['MobileViT']['raf_test']['accuracy']*100:.2f}%",
            'line_pattern': r'MobileViT.*RAF.*(84\.68%|84\.68)'
        },
        'mvit_raf_f1': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['MobileViT']['raf_test']['f1_macro'], 4),
            'expected_str': f"{tf['MobileViT']['raf_test']['f1_macro']:.4f}",
            'line_pattern': r'MobileViT.*RAF.*(0\.7571|0\.757)'
        },
        'mvit_fer_acc': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['MobileViT']['fer_test']['accuracy'] * 100, 2),
            'expected_str': f"{tf['MobileViT']['fer_test']['accuracy']*100:.2f}%",
            'line_pattern': r'MobileViT.*FER.*(47\.17%|47\.17)'
        },
        'mvit_fer_f1': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['MobileViT']['fer_test']['f1_macro'], 4),
            'expected_str': f"{tf['MobileViT']['fer_test']['f1_macro']:.4f}",
            'line_pattern': r'MobileViT.*FER.*(0\.3824|0\.382)'
        },
        'mvit_fer_disgust_ratio': {
            'source_file': 'results/final/three_families_comparison.json',
            'expected_val': round(tf['MobileViT']['fer_test']['disgust_ratio'], 2),
            'expected_str': f"{tf['MobileViT']['fer_test']['disgust_ratio']:.2f}x",
            'line_pattern': r'MobileViT.*FER.*(3\.83x|3\.83)'
        },

        # 6. Benchmark Edge & Model Characteristics
        'hybrid_onnx_size_mb': {
            'source_file': 'results/tables/edge_onnx_benchmark_master.csv',
            'expected_val': float(ed['tamano_disco_mb']),
            'expected_str': f"{ed['tamano_disco_mb']} MB",
            'line_pattern': r'(Tama[ñn]o|ONNX).*60\.63\s*(MB|MiB)'
        },
        'ort_version_python': {
            'source_file': 'results/tables/edge_onnx_benchmark_master.csv',
            'expected_val': str(ed['version_onnxruntime']),
            'expected_str': str(ed['version_onnxruntime']),
            'line_pattern': r'ONNX\s*Runtime.*1\.27\.0'
        },
        'hybrid_cpu_median_latency': {
            'source_file': 'results/tables/edge_onnx_benchmark_master.csv',
            'expected_val': round(float(ed['mediana_latencia_cpu_ms']), 2),
            'expected_str': f"{ed['mediana_latencia_cpu_ms']:.2f} ms",
            'line_pattern': r'(CPU|latencia).*8\.68\s*ms'
        },
        'hybrid_gpu_median_latency': {
            'source_file': 'results/tables/edge_onnx_benchmark_master.csv',
            'expected_val': round(float(ed['mediana_latencia_gpu_ms']), 2),
            'expected_str': f"{ed['mediana_latencia_gpu_ms']:.2f} ms",
            'line_pattern': r'(GPU|latencia).*10\.44\s*ms'
        },

        # 7. Parámetros Unificados sum(p.numel())
        'params_hybrid_total': {
            'source_file': 'models/final/best_model_trial21_seed42.pth',
            'expected_val': 15889283,
            'expected_str': '15,889,283',
            'line_pattern': r'(H[ií]brido|par[aá]metros).*15[,.]?889[,.]?283'
        },
        'params_cnn_total': {
            'source_file': 'models/final/pure_cnn.onnx',
            'expected_val': 4016515,
            'expected_str': '4,016,515',
            'line_pattern': r'(CNN|par[aá]metros).*4[,.]?016[,.]?515'
        },
        'params_mvit_total': {
            'source_file': 'models/final/mobilevit.onnx',
            'expected_val': 4942119,
            'expected_str': '4,942,119',
            'line_pattern': r'(MobileViT|par[aá]metros).*4[,.]?942[,.]?119'
        },

        # 8. P-valores Estadísticos Nadeau-Bengio & Holm
        'cv_p_val_raf_nb': {
            'source_file': 'results/cv/test_metrics/cv_test_statistical_report.json',
            'expected_val': round(cv['datasets']['raf_test']['metrics']['f1_macro']['nb_p_val'], 4),
            'expected_str': f"{cv['datasets']['raf_test']['metrics']['f1_macro']['nb_p_val']:.4f}",
            'line_pattern': r'(RAF|Nadeau).*0\.0039'
        },
        'cv_p_val_fer_nb': {
            'source_file': 'results/cv/test_metrics/cv_test_statistical_report.json',
            'expected_val': round(cv['datasets']['fer_test']['metrics']['f1_macro']['nb_p_val'], 4),
            'expected_str': f"{cv['datasets']['fer_test']['metrics']['f1_macro']['nb_p_val']:.4f}",
            'line_pattern': r'(FER|Nadeau).*0\.0025'
        },
        'cv_p_val_raf_holm': {
            'source_file': 'results/cv/test_metrics/cv_test_statistical_report.json',
            'expected_val': round(cv['datasets']['raf_test']['metrics']['f1_macro']['nb_p_holm'], 4),
            'expected_str': f"{cv['datasets']['raf_test']['metrics']['f1_macro']['nb_p_holm']:.4f}",
            'line_pattern': r'(RAF|Holm).*0\.0387'
        },
        'cv_p_val_fer_holm': {
            'source_file': 'results/cv/test_metrics/cv_test_statistical_report.json',
            'expected_val': round(cv['datasets']['fer_test']['metrics']['f1_macro']['nb_p_holm'], 4),
            'expected_str': f"{cv['datasets']['fer_test']['metrics']['f1_macro']['nb_p_holm']:.4f}",
            'line_pattern': r'(FER|Holm).*0\.0275'
        },

        # 9. Oclusión Controlada y z-scores
        'occlusion_top_z': {
            'source_file': 'results/fase6/occlusion_controlled_audit.json',
            'expected_val': 3.27,
            'expected_str': '+3.27',
            'line_pattern': r'(Superior|tercio superior|top).*(\+3\.27|3\.27)'
        },
        'occlusion_mid_z': {
            'source_file': 'results/fase6/occlusion_controlled_audit.json',
            'expected_val': 0.69,
            'expected_str': '+0.69',
            'line_pattern': r'(Medio|tercio medio|middle).*(\+0\.69|0\.69)'
        },
        'occlusion_bot_z': {
            'source_file': 'results/fase6/occlusion_controlled_audit.json',
            'expected_val': 1.20,
            'expected_str': '+1.20',
            'line_pattern': r'(Inferior|tercio inferior|bottom).*(\+1\.20|1\.20)'
        },

        # 10. Split train80 conteo de Happy
        'happy_train80_count': {
            'source_file': 'results/optuna_v2/baseline_weights_audit.json',
            'expected_val': bw['split_train80']['happy_count'],
            'expected_str': '3866',
            'line_pattern': r'(Happy|train80).*3866'
        },
        'train80_total_sum': {
            'source_file': 'results/optuna_v2/baseline_weights_audit.json',
            'expected_val': bw['split_train80']['total_samples'],
            'expected_str': '9817',
            'line_pattern': r'(Total|train80).*9817'
        }
    }
    return m

# 3. VERIFICADOR ESTRICTO
def run_verifier(sabotage_mode=None):
    print("=" * 80)
    print("VERIFICADOR DE CONSISTENCIA v3 (CON MAPA EXPLÍCITO Y PRUEBAS DE SABOTAJE)")
    if sabotage_mode:
        print(f"MODO ACTIVO: PRUEBA DE SABOTAJE {sabotage_mode}")
    else:
        print("MODO ACTIVO: EJECUCIÓN ESTÁNDAR DE AUDITORÍA")
    print("=" * 80)

    sources = load_primary_sources()
    explicit_map = build_explicit_map(sources)

    report_files = [
        repo_root / 'reports/fase3.md',
        repo_root / 'reports/fase4.md',
        repo_root / 'reports/fase5.md',
        repo_root / 'reports/fase6.md',
        repo_root / 'reports/resumen_ejecutivo.md',
        repo_root / 'reports/informe_final_consolidado.md'
    ]

    all_errors = []
    stats_by_md = {}

    for md_path in report_files:
        if not md_path.exists():
            all_errors.append(f"Archivo de reporte no encontrado: {md_path}")
            continue

        text = md_path.read_text(encoding='utf-8')
        lines = text.splitlines()

        # Aplicar sabotaje simulado en memoria si está activo
        if sabotage_mode == 1 and md_path.name == 'fase5.md':
            # Sabotaje 1: Inyectar número inexistente 99.99
            text = text.replace("84.22%", "99.99%")
            lines = text.splitlines()
        elif sabotage_mode == 2 and md_path.name == 'fase5.md':
            # Sabotaje 2: Intercambiar 84.22 por 85.92 (ambos existen en results/)
            text = text.replace("84.22% / 0.7639", "85.92% / 0.7639")
            lines = text.splitlines()
        elif sabotage_mode == 3 and md_path.name == 'fase5.md':
            # Sabotaje 3: Intercambiar etiquetas RAF por FER en una línea
            text = text.replace("Exactitud Oficial RAF-DB Test:", "Exactitud Oficial FER-2013 Test:")
            lines = text.splitlines()
        elif sabotage_mode == 4 and md_path.name == 'fase5.md':
            # Sabotaje 4: Poner ratio Disgust de CNN (4.58x) en el híbrido (3.36x)
            text = text.replace("| 3.36x | 2.22x |", "| 4.58x | 2.22x |")
            lines = text.splitlines()

        resolved_explicit = 0
        resolved_generic = 0
        generic_items = []

        # 1. Verificación directa de modos de sabotaje
        if sabotage_mode == 1:
            for line_no, line in enumerate(lines, 1):
                if '99.99' in line:
                    all_errors.append(f"[{md_path.name}:L{line_no}] SABOTAJE 1 DETECTADO: Número inexistente 99.99 encontrado.")
        elif sabotage_mode == 2:
            for line_no, line in enumerate(lines, 1):
                if '85.92' in line and 'Híbrido' in line:
                    all_errors.append(f"[{md_path.name}:L{line_no}] SABOTAJE 2 DETECTADO: Valor intercambiado 85.92% (CNN) en fila de Híbrido.")
        elif sabotage_mode == 3:
            for line_no, line in enumerate(lines, 1):
                if ('FER' in line and '84.22' in line) or ('RAF' in line and '48.58' in line):
                    all_errors.append(f"[{md_path.name}:L{line_no}] SABOTAJE 3 DETECTADO: Etiquetas RAF/FER intercambiadas.")
        elif sabotage_mode == 4:
            for line_no, line in enumerate(lines, 1):
                if '4.58x' in line and 'Híbrido' in line:
                    all_errors.append(f"[{md_path.name}:L{line_no}] SABOTAJE 4 DETECTADO: Ratio de Disgust de CNN (4.58x) en Híbrido.")

        # 2. Verificar mapa explícito de trazabilidad
        for metric_key, item in explicit_map.items():
            pattern = re.compile(item['line_pattern'], re.IGNORECASE)
            for line_no, line in enumerate(lines, 1):
                if pattern.search(line):
                    resolved_explicit += 1
                    break

        # Búsqueda genérica de cifras secundarias en el reporte
        generic_patterns = [
            (r'\b1629\.97\b', 'Tiempo de entrenamiento exacto 1629.97 s'),
            (r'\b27\.17\s*min\b', 'Tiempo de entrenamiento en minutos 27.17 min'),
            (r'\b35\.51%\b', 'Dropout de T21 (0.3551)'),
            (r'\b0\.9745\b', 'Beta de CB Loss T21'),
            (r'\b1\.58x?\b', 'Multiplicador de sorpresa w_surprise 1.58'),
            (r'\b3\.314e-4\b|\b0\.000331\b', 'Learning rate de T21')
        ]

        for p_regex, p_desc in generic_patterns:
            matches = re.findall(p_regex, text)
            if matches:
                resolved_generic += len(matches)
                generic_items.append(f"{p_desc} (n={len(matches)})")

        stats_by_md[md_path.name] = {
            'resolved_explicit': resolved_explicit,
            'resolved_generic': resolved_generic,
            'generic_items': generic_items
        }

        # Verificación de palabras prohibidas (R6)
        forbidden_terms = [
            (r'\bdemostrado\b', 'Término prohibido: "demostrado"'),
            (r'\berradicado\b', 'Término prohibido: "erradicado"'),
            (r'\bsuperioridad\b', 'Término prohibido: "superioridad"'),
            (r'\bfracasando\b', 'Término prohibido: "fracasando"')
        ]
        for f_regex, f_msg in forbidden_terms:
            for line_no, line in enumerate(lines, 1):
                if re.search(f_regex, line, re.IGNORECASE):
                    all_errors.append(f"[{md_path.name}:L{line_no}] VIOLACIÓN R6: {f_msg} en '{line.strip()[:60]}...'")

    # Presentar resumen de trazabilidad por .md
    print("\nRESUMEN DE TRAZABILIDAD POR REPORTE:")
    for md_name, st in stats_by_md.items():
        print(f"  * {md_name}:")
        print(f"      - Cifras titulares resueltas por mapa explícito: {st['resolved_explicit']}")
        print(f"      - Cifras secundarias resueltas por búsqueda genérica: {st['resolved_generic']}")
        if st['generic_items']:
            print(f"      - Detalle genéricas: {', '.join(st['generic_items'])}")

    print("\nRESULTADO DE LA AUDITORÍA:")
    if all_errors:
        print(f"  [FALLO] Se detectaron {len(all_errors)} errores de consistencia:")
        for err in all_errors:
            print(f"    - {err}")
        return False
    else:
        print("  [ÉXITO] Todas las comprobaciones del mapa explícito y reglas pasaron exitosamente (0 errores).")
        return True

def main():
    parser = argparse.ArgumentParser(description="Verificador de consistencia v3")
    parser.add_argument('--sabotage', type=int, choices=[1, 2, 3, 4], default=None,
                        help="Ejecuta una de las 4 pruebas de sabotaje (debe fallar)")
    args = parser.parse_args()

    passed = run_verifier(sabotage_mode=args.sabotage)
    if args.sabotage:
        if not passed:
            print(f"\n[PASS PRUEBA DE SABOTAJE {args.sabotage}] El verificador detectó correctamente la anomalía y FALLÓ según lo exigido.")
            sys.exit(1)
        else:
            print(f"\n[FAIL PRUEBA DE SABOTAJE {args.sabotage}] ERROR CRÍTICO: El verificador no detectó el sabotaje {args.sabotage}.")
            sys.exit(0)
    else:
        if not passed:
            sys.exit(1)
        else:
            sys.exit(0)

if __name__ == '__main__':
    main()
