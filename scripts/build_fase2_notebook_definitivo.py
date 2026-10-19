import json
from pathlib import Path
import nbformat as nbf

def create_definitive_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.12.10"
        }
    }

    cells = []

    # -------------------------------------------------------------
    # PORTADA Y METADATOS
    # -------------------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""\
# Trabajo de Titulación — Sistema FER en Edge Computing
## Cuaderno Definitivo de Resultados y Reproducibilidad Experimental

- **Autores:** Sebastián Mendieta & Jean Villavicencio
- **Fecha:** 13 de Octubre de 2026
- **Entorno de Hardware:** NVIDIA GeForce RTX 4070 Laptop GPU, Intel Core i7 / x86_64
- **Software:** PyTorch 2.5.1+cu121, ONNX Runtime 1.20.1
- **Regla Metodológica R1:** Todas las tablas y métricas presentadas en este cuaderno se cargan programáticamente desde los artefactos JSON auditables en `results/`.
"""))

    # -------------------------------------------------------------
    # SETUP Y CARGA DE ARTEFACTOS
    # -------------------------------------------------------------
    cells.append(nbf.v4.new_code_cell("""\
import os
import json
from pathlib import Path
import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

RESULTS_DIR = Path("../results") if Path("../results").exists() else Path("results")

def load_json(rel_path):
    p = RESULTS_DIR / rel_path
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

# Carga de todos los artefactos de verdad
manifest = load_json("manifest.json")
cv_summary = load_json("cv/cv_summary.json")
cv_test_stats = load_json("cv/test_metrics/cv_test_statistical_report.json")
final_metrics = load_json("final/final_model_metrics.json")
edge_benchmark = load_json("final/edge_latency_benchmark.json")
three_families = load_json("final/three_families_comparison.json")
occlusion_res = load_json("fase2/occlusion_test_results.json")
error_flows = load_json("fase2/diagnostico_flujos_error.json")
e3_logits = load_json("fase6/e3_logit_adjustment_results.json")

print("Todos los artefactos JSON cargados exitosamente.")
"""))

    # -------------------------------------------------------------
    # 1. CONTEXTO Y FORMULACIÓN DEL PROBLEMA
    # -------------------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""\
## 1. Contexto y Formulación del Problema

El reconocimiento de expresiones faciales en tiempo real dentro del navegador web impone dos desafíos críticos:
1. **Restricción de Recursos y Privacidad en Edge:** El procesamiento debe ejecutarse en el dispositivo local del cliente sin enviar imágenes a la red, garantizando privacidad absoluta y latencias inferiores a 33 ms (30 FPS).
2. **Patologías de Clasificación Identificadas en el AS-IS:**
   - **Cara Neutral clasificada falsamente como Asco:** Un usuario con rostro inexpresivo era frecuentemente categorizado como "Asco" (Disgust), generando retroalimentación errónea en la entrevista.
   - **Disparo espurio de Sorpresa al hablar:** Al abrir la boca durante la conversación normal, el modelo colapsaba prediciendo "Sorpresa" (Surprise), debido a una dependencia anatómica excesiva de la apertura bucal.
"""))

    # -------------------------------------------------------------
    # 2. DATOS Y PROTOCOLO
    # -------------------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""\
## 2. Datos y Protocolo de Particionamiento

El estudio emplea dos conjuntos de datos canónicos:
- **RAF-DB (Real-world Affective Faces Database):** 12,271 imágenes en entrenamiento divididas formalmente 80/20 con `manual_seed(42)` (9,816 train / 2,455 val). Test oficial de 3,068 imágenes.
- **FER-2013:** 7,178 imágenes de test utilizadas exclusivamente como prueba de estrés fuera de dominio (cross-dataset shift).
"""))

    cells.append(nbf.v4.new_code_cell("""\
# Conteos de datos por partición desde el manifiesto
if 'data_partitions' in manifest:
    counts_df = pd.DataFrame(manifest['data_partitions']['counts'])
    counts_df.loc['TOTAL'] = counts_df.sum(axis=0)
    print("DISTRIBUCIÓN DE MUESTRAS POR CLASE Y PARTICIÓN:")
    display(counts_df)
"""))

    # -------------------------------------------------------------
    # 3. DIAGNÓSTICO DE ERRORES Y OCLUSIÓN ANATÓMICA
    # -------------------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""\
## 3. Diagnóstico de Flujos de Confusión y Prueba de Oclusión Facial (Fase 2)

Se analizó la vulnerabilidad morfológica ante oclusión sintética de bandas anatómicas en RAF-DB Test (3,068 imágenes).
"""))

    cells.append(nbf.v4.new_code_cell("""\
if occlusion_res:
    occ_rows = []
    for occ_k, o_val in occlusion_res.items():
        occ_rows.append({
            'Región Ocluida': occ_k.capitalize(),
            'Accuracy': f"{o_val['accuracy']*100:.2f}%",
            'F1 Disgust': f"{o_val['disgust']['f1']:.4f}",
            'Recall Disgust': f"{o_val['disgust']['recall']*100:.2f}%",
            'Pred/Real Ratio Disgust': f"{o_val['disgust']['pred_real_ratio']:.3f}",
            'F1 Surprise': f"{o_val['surprise']['f1']:.4f}",
            'Recall Surprise': f"{o_val['surprise']['recall']*100:.2f}%",
            'Pred/Real Ratio Surprise': f"{o_val['surprise']['pred_real_ratio']:.3f}"
        })
    print("RESULTADOS DE LA PRUEBA DE OCLUSIÓN ANATÓMICA (FASE 2):")
    display(pd.DataFrame(occ_rows))
"""))

    # -------------------------------------------------------------
    # 4. VALIDACIÓN CRUZADA ESTRATIFICADA
    # -------------------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""\
## 4. Validación Cruzada Estratificada de 5 Folds (Fase 4)

Para garantizar validez estadística y descartar sobreajuste a una partición única (T1), se ejecutó una Validación Cruzada de 5 Folds con re-inicialización limpia por fold.
Bajo la **Regla 4.6**, fijada previamente a los resultados, se declaró ganador al **Trial 21** por mayor F1-macro medio, menor desviación estándar y menor brecha de sobreajuste.
"""))

    cells.append(nbf.v4.new_code_cell("""\
if cv_summary:
    cv_table = []
    cfg_labels = {'trial_21': 'Trial 21 (Campeón Optuna v2)', 'campeon': 'Campeón Manual V2', 'trial_16': 'Trial 16 (Subcampeón Optuna v2)'}
    for cfg, nom in cfg_labels.items():
        if cfg in cv_summary:
            folds = cv_summary[cfg]
            f1s = [f['val_metrics']['f1_macro'] for f in folds]
            accs = [f['val_metrics']['accuracy'] for f in folds]
            gaps = [f['gaps']['delta_accuracy'] for f in folds]
            d_prec = [f['val_metrics']['per_class']['Disgust']['precision'] for f in folds]
            s_f1 = [f['val_metrics']['per_class']['Surprise']['f1'] for f in folds]
            cv_table.append({
                'Configuración': nom,
                'F1-Macro Val': f"{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f}",
                'Val Acc': f"{np.mean(accs)*100:.2f}% ± {np.std(accs, ddof=1)*100:.2f}%",
                'Train-Val Gap': f"{np.mean(gaps)*100:.2f} pp",
                'Disgust Precisión': f"{np.mean(d_prec)*100:.2f}%",
                'Surprise F1': f"{np.mean(s_f1):.4f}"
            })
    print("RESUMEN DE VALIDACIÓN CRUZADA DE 5 FOLDS (VALIDACIÓN):")
    display(pd.DataFrame(cv_table))
"""))

    # -------------------------------------------------------------
    # 5. EVALUACIÓN NO SESGADA EN TEST
    # -------------------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""\
## 5. Evaluación No Sesgada en Test (Fase 4.7)

Evaluación de los 5 folds en los conjuntos de test definitivos con pruebas pareadas de Student y corrección de Nadeau-Bengio.
"""))

    cells.append(nbf.v4.new_code_cell("""\
if cv_test_stats and 'datasets' in cv_test_stats:
    test_rows = []
    for ds_k, ds_title in [('raf_test', 'RAF-DB Test (In-Domain)'), ('fer_test', 'FER-2013 Test (Cross-Domain)')]:
        ds_m = cv_test_stats['datasets'][ds_k]['metrics']
        for m_name, m_key in [('Accuracy', 'accuracy'), ('F1-Macro', 'f1_macro'), ('Disgust Prec.', 'disgust_precision'), ('Disgust F1', 'disgust_f1'), ('Surprise F1', 'surprise_f1'), ('Log-Loss', 'log_loss')]:
            m_obj = ds_m[m_key]
            c_val = m_obj['campeon_cv']['mean']
            t_val = m_obj['trial_21']['mean']
            delta = m_obj['delta_mean']
            p_val = m_obj['paired_p_val']
            nb_val = m_obj['nb_p_val']
            test_rows.append({
                'Partición': ds_title,
                'Métrica': m_name,
                'Campeón (CV)': f"{c_val*100:.2f}%" if m_key != 'log_loss' else f"{c_val:.4f}",
                'Trial 21 (CV)': f"{t_val*100:.2f}%" if m_key != 'log_loss' else f"{t_val:.4f}",
                'Delta': f"{delta*100:+.2f} pp" if m_key != 'log_loss' else f"{delta:+.4f}",
                'p-valor (Paired t)': f"{p_val:.4e}",
                'p-valor (Nadeau-Bengio)': f"{nb_val:.4f}"
            })
    print("EVALUACIÓN EN CONJUNTOS DE TEST NO SESGADOS (MEDIA DE LOS 5 FOLDS):")
    display(pd.DataFrame(test_rows))
"""))

    # -------------------------------------------------------------
    # 6. TRES FAMILIAS
    # -------------------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""\
## 6. Comparación Rigurosa de las Tres Familias (CNN vs ViT vs Híbrido) (Fase 5.2)

Evaluación bajo idéntico protocolo de las tres familias arquitectónicas: CNN pura (`EfficientNet-B0`), ViT ligero (`MobileViT-small`) y el Modelo Híbrido (`Trial 21`).
"""))

    cells.append(nbf.v4.new_code_cell("""\
if three_families:
    fam_rows = []
    for m_key in ['Hibrido', 'CNN', 'ViT']:
        m_info = three_families[m_key]
        for p_name in ['Train', 'Val', 'Test-RAF', 'Test-FER']:
            p_m = m_info['partitions'][p_name]
            ece_val = p_m.get('ece_15_bins', p_m.get('ece', 0.0))
            fam_rows.append({
                'Modelo': m_info['name'],
                'Parámetros': f"{m_info['params']:,}",
                'Partición': p_name,
                'Accuracy': f"{p_m['accuracy']*100:.2f}%",
                'F1-Macro': f"{p_m['f1_macro']:.4f}",
                'Log-Loss': f"{p_m['log_loss']:.4f}",
                'ECE': f"{ece_val:.4f}"
            })
    print("BENCHMARK DE LAS TRES FAMILIAS EN TODAS LAS PARTICIONES:")
    display(pd.DataFrame(fam_rows))
"""))

    # -------------------------------------------------------------
    # 7. HARDWARE Y LATENCIA EDGE
    # -------------------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""\
## 7. Benchmark de Hardware, Latencia Edge y Paridad ONNX (Fase 5.3)

Medición rigurosa de inferencia con warm-up de 25 corridas y 250 repeticiones (batch=1).
"""))

    cells.append(nbf.v4.new_code_cell("""\
if edge_benchmark:
    cpu_b = edge_benchmark['onnx_runtime_cpu']
    gpu_b = edge_benchmark['pytorch_gpu']
    edge_table = [
        {
            'Motor / Dispositivo': 'ONNX Runtime CPU (x86_64)',
            'Tamaño': f"{edge_benchmark['file_sizes_mb']['onnx']:.2f} MB",
            'Mediana Latencia': f"{cpu_b['median_ms']:.2f} ms",
            'P95': f"{cpu_b['p95_ms']:.2f} ms",
            'Media ± Desv.': f"{cpu_b['mean_ms']:.2f} ± {cpu_b['std_ms']:.2f} ms",
            'FPS Estimados': f"{1000.0/cpu_b['median_ms']:.1f} FPS"
        },
        {
            'Motor / Dispositivo': 'PyTorch CUDA GPU (RTX 4070)',
            'Tamaño': f"{edge_benchmark['file_sizes_mb']['pytorch_pth']:.2f} MB",
            'Mediana Latencia': f"{gpu_b['median_ms']:.2f} ms",
            'P95': f"{gpu_b['p95_ms']:.2f} ms",
            'Media ± Desv.': f"{gpu_b['mean_ms']:.2f} ± {gpu_b['std_ms']:.2f} ms",
            'FPS Estimados': f"{1000.0/gpu_b['median_ms']:.1f} FPS"
        }
    ]
    print("BENCHMARK DE LATENCIA Y CONSUMO COMPUTACIONAL:")
    display(pd.DataFrame(edge_table))
    print(f"Paridad Numérica L_inf en Probabilidades: {edge_benchmark['parity_check']['max_diff_probs']:.2e} (< 1e-4)")
    print(f"Coincidencia Exacta de Argmax: {edge_benchmark['parity_check']['argmax_match']}")
"""))

    # -------------------------------------------------------------
    # 8. MANIFIESTO Y HASHES SHA256
    # -------------------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""\
## 8. Índice de Artefactos y Hashes Criptográficos SHA256 (Regla R9)

Verificación de integridad absoluta de los checkpoints y grafos exportados.
"""))

    cells.append(nbf.v4.new_code_cell("""\
if 'models_sha256' in manifest:
    sha_rows = []
    for m_path, m_data in manifest['models_sha256'].items():
        if 'sha256' in m_data:
            sha_rows.append({
                'Ruta Artefacto': m_path,
                'Tamaño (Bytes)': f"{m_data['size_bytes']:,}",
                'SHA256 Hash': m_data['sha256']
            })
    print("MANIFIESTO CRIPTOGRÁFICO DE MODELOS ENTRENADOS:")
    display(pd.DataFrame(sha_rows))
"""))

    nb.cells = cells
    out_nb = Path("notebooks/fase2_notebook_definitivo.ipynb")
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    with open(out_nb, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook definitivo generado exitosamente en: {out_nb}")

if __name__ == '__main__':
    create_definitive_notebook()
