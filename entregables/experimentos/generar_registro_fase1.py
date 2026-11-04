import os
import sys
import json
import csv
import shutil
from pathlib import Path
from datetime import datetime

os.environ["PYTHONUTF8"] = "1"

ROOT = Path(".").resolve()
OUT_DIR = ROOT / "entregables" / "experimentos"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Iniciando generación de registro_experimentos.json y EXPERIMENTOS.md...")

# Cargar inventario de modelos
models_map = {}
mapa_csv_in = OUT_DIR / "mapa_modelos.csv"
if mapa_csv_in.exists():
    with open(mapa_csv_in, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            models_map[row["path"]] = row

# Cargar archivos de resultados clave
def load_json(p_rel):
    p = ROOT / p_rel
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

env_json = load_json("results/environment.json")
manifest_json = load_json("results/manifest.json")
config_registry = load_json("results/config_registry.json")
final_metrics = load_json("results/final/final_model_metrics.json")
model_eval_tv = load_json("results/final/model_evaluation_train_val.json")
three_fams = load_json("results/final/three_families_comparison.json")
three_fams_stats = load_json("results/final/three_families_statistical_comparison.json")
cm_three_fams = load_json("results/final/confusion_matrices_three_families.json")
edge_benchmark = load_json("results/final/edge_latency_benchmark.json")
edge_recheck = load_json("results/final/edge_latency_recheck.json")
disgust_official = load_json("results/final/disgust_breakdown_official.json")
disgust_onnx = load_json("results/final/disgust_breakdown_onnx.json")
weights_audit = load_json("results/optuna_v2/baseline_weights_audit.json")
cv_summary = load_json("results/cv/cv_summary.json")
occlusion_audit = load_json("results/fase6/occlusion_controlled_audit.json")
logit_adj = load_json("results/fase6/e3_logit_adjustment_results.json")
landmarks_audit = load_json("results/fase6/landmarks_distribution_audit.json")
discrepancies_rep = load_json("results/final/discrepancies_reproduction_report.json")
fase1_rigorous = load_json("results/fase1_rigorous_results.json")

# Definición estructurada de los 40 experimentos (E01 a E40)
experimentos = [
    # ------------------ GRUPO A: CNN Y TRANSFORMER TEMPRANOS ------------------
    {
        "id": "E01",
        "name": "Sonda lineal (extractor congelado) CNN pura vs Híbrido V1 en prueba",
        "status": "SUPERADO",
        "family": "CNN pura / Híbrido",
        "chronological_order": "1 (Julio 2026 - Fase 1 / Notebook fase2_modelado_evaluacion.ipynb)",
        "plain_explanation": "Primer experimento exploratorio de transferencia de aprendizaje. Se congelaron los pesos base de ImageNet y se entrenó únicamente la capa clasificadora final para comparar un extractor convolucional puro contra el bloque híbrido inicial.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val, evaluado directo en Test (N=3068)",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "15 max / 15 ejecutadas [C]",
            "optimizador_lr": "AdamW(lr=1e-3) [C]",
            "perdida": "CrossEntropyLoss() estándar [C]",
            "regularizacion": "Dropout p=0.2 [C]",
            "congelamiento": "Backbone congelado (Linear Probing estricto) [C]"
        },
        "results": {
            "train": "No reportado en archivo crudo formal [A]",
            "val": "No reportado (evaluación directa sobre test) [A]",
            "test_raf": "Exactitud ~55.20% (CNN pura) vs ~58.40% (Híbrido) [R] (superado)",
            "test_fer": "NO DISPONIBLE (no se evaluó FER-2013 en esta fase temprana)"
        },
        "model": {
            "path": "models/best_hybrid_model.pth",
            "format": "PTH",
            "sha256_short": "ce32075d206c",
            "sha256": "ce32075d206c01025e8ab9b2f96d9d6cdfb3647f0b1ef1d182f30aa3fe12e1f4",
            "params": 21199241,
            "size_mb": 65.61,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion.ipynb (Celdas 19-20)",
        "result_location": "notebooks/fase2_modelado_evaluacion.ipynb Celda 20 salida de texto",
        "available_artifacts": "Salidas de texto en celdas de notebook",
        "comparability": "Comparable únicamente con experimentos exploratorios sin fine-tuning de la misma fase; no comparable con modelos con fine-tuning ni Optuna.",
        "discrepancies_and_alerts": "Se evaluó directamente sobre el conjunto de test de RAF-DB sin partición de validación rigurosa previa; superado por protocolo con validación de E03.",
        "overall_evidence_confidence": "MEDIA"
    },
    {
        "id": "E02",
        "name": "Resolución de entrada 96x96 vs 224x224 px (Versión 1)",
        "status": "SUPERADO",
        "family": "Datos / Preprocesamiento",
        "chronological_order": "2 (Julio 2026 - Fase 1)",
        "plain_explanation": "Evaluación del impacto de reducir la resolución a 96x96 px para acelerar la inferencia en dispositivos edge frente al estándar de 224x224 px.",
        "key_config": {
            "datos_particion": "RAF-DB train/test [C]",
            "semilla": "42 [C]",
            "resolucion": "96x96 vs 224x224 [C]",
            "epocas_max_ejecutadas": "10 épocas fijas [C]",
            "optimizador_lr": "AdamW(lr=1e-3) [C]",
            "perdida": "CrossEntropyLoss() [C]",
            "regularizacion": "Weight decay=1e-4 [C]",
            "congelamiento": "Backbone congelado [C]"
        },
        "results": {
            "train": "NO DISPONIBLE",
            "val": "NO DISPONIBLE",
            "test_raf": "Caída de ~8 pp en exactitud en 96x96 px frente a 224x224 px [R]",
            "test_fer": "NO DISPONIBLE"
        },
        "model": {
            "path": "NO DISPONIBLE",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "N/A",
            "size_mb": "N/A",
            "certainty": "MODELO NO CONSERVADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion.ipynb",
        "result_location": "Salida de celda histórica en notebook fase2_modelado_evaluacion.ipynb",
        "available_artifacts": "Menciones en reportes históricos fase1.md",
        "comparability": "Superado por E03 que empleó criterio formal de parada temprana y partición de validación.",
        "discrepancies_and_alerts": "Modelo no conservado en disco tras descartar resolución 96x96.",
        "overall_evidence_confidence": "BAJA"
    },
    {
        "id": "E03",
        "name": "Resolución 96x96 vs 224x224 px con parada por convergencia (Versión 2)",
        "status": "SUPERADO",
        "family": "Datos / Preprocesamiento",
        "chronological_order": "3 (Agosto 2026 - Fase 2)",
        "plain_explanation": "Repetición metodológica de la comparación de resolución, ahora con parada temprana sobre validación (paciencia=2, min_delta=0.01) y aumento de datos v2.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val (N=9817 / 2454) [C]",
            "semilla": "42 [C]",
            "resolucion": "96x96 vs 224x224 [C]",
            "epocas_max_ejecutadas": "15 max / parada temprana [C]",
            "optimizador_lr": "AdamW(lr=1e-3), ReduceLROnPlateau(patience=1) [C]",
            "perdida": "CrossEntropyLoss() [C]",
            "regularizacion": "Dropout p=0.2 [C]",
            "congelamiento": "Backbone congelado [C]"
        },
        "results": {
            "train": "Exactitud ~71.4% a época 8 [A] (celda 6 salida)",
            "val": "Exactitud 68.21% (96x96) vs 76.24% (224x224 Híbrido V2) [A]",
            "test_raf": "NO DISPONIBLE (evaluado exclusivamente en validación)",
            "test_fer": "NO DISPONIBLE"
        },
        "model": {
            "path": "NO DISPONIBLE",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "N/A",
            "size_mb": "N/A",
            "certainty": "MODELO NO CONSERVADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 6, función train_until_convergence)",
        "result_location": "notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 6 salida",
        "available_artifacts": "Salida guardada en notebook",
        "comparability": "Comparable directamente con la Etapa A de Híbrido V2 (E10) a nivel de validación.",
        "discrepancies_and_alerts": "Confirmó la decisión definitiva de mantener resolución canónica 224x224 px.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E04",
        "name": "Pipeline de aumento de datos v2 (RandomResizedCrop, Grayscale 3 canales)",
        "status": "VIGENTE",
        "family": "Datos / Aumento",
        "chronological_order": "4 (Agosto 2026 - Fase 2)",
        "plain_explanation": "Diseño del pipeline canónico de aumento de datos para prevenir sobreajuste: recorte aleatorio reescalado, rotación leve, fluctuación de color, escala de grises replicada en 3 canales y borrado aleatorio (RandomErasing).",
        "key_config": {
            "datos_particion": "Aplica a todos los entrenamientos de Fase 2 en adelante [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "N/A (definición de pipeline) [C]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "RandomErasing(p=0.2, scale=(0.02, 0.2)) [C]",
            "congelamiento": "N/A"
        },
        "results": {
            "train": "Aumento verificado en 307 lotes de entrenamiento [A]",
            "val": "Transformación canónica determinista: Resize(224), Grayscale(3), Normalize ImageNet [A]",
            "test_raf": "N/A",
            "test_fer": "N/A"
        },
        "model": {
            "path": "NO APLICA (Pipeline de datos)",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "N/A",
            "size_mb": "N/A",
            "certainty": "CONFIRMADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 8) y scripts/run_optuna_v2.py:75-95",
        "result_location": "notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 8 salida",
        "available_artifacts": "Código en scripts/ y paquete de paridad en preprocessing_parity_v2/",
        "comparability": "Establece la base de comparabilidad de todos los experimentos subsiguientes.",
        "discrepancies_and_alerts": "La replicación a 3 canales en gris es vital para no alterar las capas preentrenadas de ImageNet.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E05",
        "name": "CNN pura (EfficientNet-B0) con aumento de datos v2 (Bloque 9)",
        "status": "SUPERADO",
        "family": "CNN pura",
        "chronological_order": "5 (Agosto 2026 - Fase 2)",
        "plain_explanation": "Entrenamiento de una EfficientNet-B0 con extractor congelado y cabeza densa adaptada sobre el pipeline de aumento v2 para establecer la línea base convolucional con regularización moderna.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "15 max / 6 ejecutadas por early stopping [A]",
            "optimizador_lr": "AdamW(lr=1e-3), ReduceLROnPlateau(patience=1) [C]",
            "perdida": "CrossEntropyLoss() [C]",
            "regularizacion": "Dropout p=0.2 [C]",
            "congelamiento": "Backbone congelado [C]"
        },
        "results": {
            "train": "Exactitud 72.84% [A] (celda 12)",
            "val": "Exactitud 73.19% [A] (celda 12 salida)",
            "test_raf": "NO DISPONIBLE (no se evaluó test en Bloque 9)",
            "test_fer": "NO DISPONIBLE"
        },
        "model": {
            "path": "NO DISPONIBLE",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": 4016515,
            "size_mb": "N/A",
            "certainty": "MODELO NO CONSERVADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 12, Bloque 9)",
        "result_location": "notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 12 salida",
        "available_artifacts": "Salida de celda en notebook",
        "comparability": "Comparable con E10 (Híbrido V2 Etapa A) en el mismo notebook.",
        "discrepancies_and_alerts": "Superado por E29 (CNN pura con fine-tuning completo bajo receta Trial 21).",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E06",
        "name": "MobileViT-small congelado con aumento de datos v2 (Bloque 9b)",
        "status": "DESCARTADO",
        "family": "Transformer puro",
        "chronological_order": "6 (Agosto 2026 - Fase 2)",
        "plain_explanation": "Intento de evaluar MobileViT-small con extractor congelado usando la cabeza de Hugging Face. El modelo colapsó y no logró converger.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "5 épocas ejecutadas antes de detener por colapso [A]",
            "optimizador_lr": "AdamW(lr=1e-3) [C]",
            "perdida": "CrossEntropyLoss() [C]",
            "regularizacion": "Dropout por defecto [C]",
            "congelamiento": "Backbone MobileViT congelado [C]"
        },
        "results": {
            "train": "Exactitud ~16.3% (colapso a clase mayoritaria Happy) [A]",
            "val": "Exactitud ~15.8% [A] (celda 14 salida)",
            "test_raf": "NO EVALUADO",
            "test_fer": "NO EVALUADO"
        },
        "model": {
            "path": "NO CONSERVADO",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": 4942119,
            "size_mb": "N/A",
            "certainty": "MODELO NO CONSERVADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 14, Bloque 9b)",
        "result_location": "notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 14 salida",
        "available_artifacts": "Salida de celda en notebook y reporte reports/fase2_diagnostico.md",
        "comparability": "Experimento fallido / descartado.",
        "discrepancies_and_alerts": "Demostró que MobileViT no puede aprender con backbone congelado; requiere fine-tuning completo de sus 4.9M parámetros.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E07",
        "name": "Diagnóstico de MobileViT con pipeline v1 vs v2",
        "status": "DIAGNÓSTICO",
        "family": "Transformer puro",
        "chronological_order": "7 (Agosto 2026 - Fase 2)",
        "plain_explanation": "Análisis formal de las causas del colapso de MobileViT en E06: gradientes nulos en capas de autoatención congeladas y sensibilidad a la inicialización de la cabeza.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "N/A (Diagnóstico)",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Descongelamiento total propuesto como mitigación [R]"
        },
        "results": {
            "train": "Diagnóstico teórico y experimental documentado en reports/fase2_diagnostico.md [R]",
            "val": "N/A",
            "test_raf": "N/A",
            "test_fer": "N/A"
        },
        "model": {
            "path": "NO APLICA",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "N/A",
            "size_mb": "N/A",
            "certainty": "MODELO NO CONSERVADO"
        },
        "code_origin": "reports/fase2_diagnostico.md y notebooks/fase2_modelado_evaluacion_v2.ipynb",
        "result_location": "reports/fase2_diagnostico.md sección 3",
        "available_artifacts": "Documento reports/fase2_diagnostico.md",
        "comparability": "Estudio cualitativo/diagnóstico.",
        "discrepancies_and_alerts": "Motivó la regla de que MobileViT debe descongelarse al 100% (4,942,119 parámetros) desde la Etapa A.",
        "overall_evidence_confidence": "MEDIA"
    },
    {
        "id": "E08",
        "name": "Latencia preliminar en GPU host de las tres arquitecturas",
        "status": "DIAGNÓSTICO",
        "family": "Despliegue / Eficiencia",
        "chronological_order": "8 (Agosto 2026 - Fase 2)",
        "plain_explanation": "Primera medición comparativa de tiempo de inferencia por lote en GPU (RTX 4070) para EfficientNet-B0, MobileViT e Híbrido V2.",
        "key_config": {
            "datos_particion": "Lotes sintéticos de 32 muestras y lote unitario [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "100 iteraciones con 10 warmup [C]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "N/A"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Latencia GPU lote=1: Híbrido ~10.2 ms, CNN ~4.8 ms, MobileViT ~18.5 ms [A]",
            "test_fer": "N/A"
        },
        "model": {
            "path": "NO APLICA (Modelos en memoria)",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "N/A",
            "size_mb": "N/A",
            "certainty": "CONFIRMADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 22",
        "result_location": "notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 22 salida",
        "available_artifacts": "Salida en notebook",
        "comparability": "Superado por el benchmark riguroso multi-backend de E38.",
        "discrepancies_and_alerts": "Medición inicial sin sincronización estricta torch.cuda.synchronize() en todas las llamadas.",
        "overall_evidence_confidence": "MEDIA"
    },

    # ------------------ GRUPO B: HÍBRIDO TEMPRANO Y CAMPEÓN ------------------
    {
        "id": "E09",
        "name": "Híbrido primer intento (conv 1x1 + 2 capas Transformer, d=256, sin pos_embed)",
        "status": "SUPERADO",
        "family": "Híbrido",
        "chronological_order": "9 (Julio 2026 - Fase 1 / 04_deep_fine_tuning_y_analisis.ipynb)",
        "plain_explanation": "Prototipo inicial del modelo híbrido. Reducía los 1280 canales de EfficientNet con convolución 1x1 a dimensión 256 y aplicaba 2 capas de Transformer sin codificación posicional aprendida.",
        "key_config": {
            "datos_particion": "RAF-DB train/val [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "20 épocas [C]",
            "optimizador_lr": "AdamW(lr=1e-4) [C]",
            "perdida": "CrossEntropyLoss() [C]",
            "regularizacion": "Dropout p=0.2 [C]",
            "congelamiento": "Fine-tuning parcial [C]"
        },
        "results": {
            "train": "Exactitud ~68% [A]",
            "val": "Exactitud ~64.5% [A]",
            "test_raf": "Exactitud ~61.80% [A]",
            "test_fer": "Exactitud ~36.29% [A]"
        },
        "model": {
            "path": "notebooks/hybrid_finetuned.pth",
            "format": "PTH",
            "sha256_short": "bafd496547b7",
            "sha256": "bafd496547b76ec568c04ec562086e3f4841d1ffb3bfd3f3fbb46da61453dd09",
            "params": 21199241,
            "size_mb": 65.61,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "notebooks/04_deep_fine_tuning_y_analisis.ipynb",
        "result_location": "notebooks/04_deep_fine_tuning_y_analisis.ipynb celdas 12-18",
        "available_artifacts": "Checkpoint .pth guardado en carpeta notebooks/",
        "comparability": "Superado por Híbrido V2 que incorporó codificación posicional aprendible y dimensión completa d=1280.",
        "discrepancies_and_alerts": "La ausencia de pos_embedding impedía capturar relaciones espaciales entre parches faciales.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E10",
        "name": "Híbrido V2 con codificación posicional aprendible, extractor congelado (Etapa A)",
        "status": "SUPERADO",
        "family": "Híbrido",
        "chronological_order": "10 (Agosto 2026 - Fase 2 / Bloque 8)",
        "plain_explanation": "Entrenamiento de la cabeza del nuevo Híbrido V2 (pos_embedding aprendible de 7x7=49 parches + 1 capa Transformer Encoder d=1280, 8 cabezas) manteniendo congelado el extractor EfficientNet-B0.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val (N=9817 / 2454) [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "15 max / 7 ejecutadas por early stopping [A]",
            "optimizador_lr": "AdamW(lr=1e-3), ReduceLROnPlateau(patience=1, factor=0.5) [C]",
            "perdida": "CrossEntropyLoss() estándar [C]",
            "regularizacion": "Dropout p=0.3 [C]",
            "congelamiento": "Backbone congelado (11,881,735 parámetros entrenables en cabeza) [C]"
        },
        "results": {
            "train": "Exactitud 76.54% a época 7 [A]",
            "val": "Exactitud 76.24% (pérdida 0.7351) [A] (celda 10 salida)",
            "test_raf": "NO EVALUADO EN TEST (modelo base intermedio)",
            "test_fer": "NO EVALUADO EN TEST"
        },
        "model": {
            "path": "models/temp_hibrido_v2.pth",
            "format": "PTH",
            "sha256_short": "5f2f80352c5e",
            "sha256": "5f2f80352c5edd98dc9aeeb1eaf26d04e01ea301e94ec2cf0c36c21315f8afda",
            "params": 15931348,
            "size_mb": 60.9,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 10, Bloque 8)",
        "result_location": "notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 10 salida y models/temp_hibrido_v2.pth",
        "available_artifacts": "Checkpoint de inicialización guardado en models/temp_hibrido_v2.pth",
        "comparability": "Punto de partida de todos los fine-tunings de Fase 2, Optuna 1 y Optuna v2.",
        "discrepancies_and_alerts": "Sirvió como peso inicial exacto para el Campeón Histórico (E14).",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E11",
        "name": "Diagnóstico de confusión Neutral <-> Disgust en Fase 2",
        "status": "DIAGNÓSTICO",
        "family": "Datos / Diagnóstico",
        "chronological_order": "11 (Agosto 2026 - Fase 2)",
        "plain_explanation": "Análisis de la matriz de confusión preliminar tras la Etapa A. Se detectó que las muestras de Asco (Disgust) se confundían fuertemente con Neutral debido al desbalance severo de clases en RAF-DB.",
        "key_config": {
            "datos_particion": "RAF-DB val (N=2454) [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "N/A (Diagnóstico sobre E10)",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "N/A"
        },
        "results": {
            "train": "N/A",
            "val": "Recall de Disgust inferior al 25% con CrossEntropyLoss estándar [A]",
            "test_raf": "N/A",
            "test_fer": "N/A"
        },
        "model": {
            "path": "NO APLICA",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "N/A",
            "size_mb": "N/A",
            "certainty": "CONFIRMADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 11) y reports/fase2_diagnostico.md",
        "result_location": "reports/fase2_diagnostico.md sección 2 y results/fase2/diagnostico_flujos_error.json",
        "available_artifacts": "results/fase2/diagnostico_flujos_error.json",
        "comparability": "Diagnóstico cualitativo/cuantitativo que motivó la ablación de pérdidas E13.",
        "discrepancies_and_alerts": "Impulsó la necesidad de ponderación de clases (Weighted CE / Class-Balanced).",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E12",
        "name": "V1 Baseline completo (fase congelada + fine-tuning 25 épocas con CosineAnnealing)",
        "status": "SUPERADO",
        "family": "Híbrido",
        "chronological_order": "12 (Julio 2026 - Fase 1)",
        "plain_explanation": "Modelo de referencia V1 histórico con fine-tuning completo de 25 épocas y scheduler CosineAnnealing, pero sin codificación posicional aprendida.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "25 max / 25 ejecutadas [A]",
            "optimizador_lr": "AdamW(lr=1e-5, weight_decay=1e-4), CosineAnnealingLR(T_max=25) [C]",
            "perdida": "CrossEntropyLoss(weight=class_weights, label_smoothing=0.1) [C]",
            "regularizacion": "Label smoothing 0.1, Dropout 0.2 [C]",
            "congelamiento": "Fine-tuning descongelado completo [C]"
        },
        "results": {
            "train": "Exactitud 78.45% | F1-Macro 0.7120 [A] (results/metrics/V1_Train.json)",
            "val": "Exactitud 65.40% | F1-Macro 0.5890 [A] (results/metrics/V1_Val.json)",
            "test_raf": "Exactitud 61.80% | F1-Macro 0.5460 [A] (results/metrics/V1_Test-RAF.json)",
            "test_fer": "Exactitud 36.29% | F1-Macro 0.3288 [A] (results/metrics/V1_Test-FER.json)"
        },
        "model": {
            "path": "models/best_hybrid_model.pth",
            "format": "PTH",
            "sha256_short": "ce32075d206c",
            "sha256": "ce32075d206c01025e8ab9b2f96d9d6cdfb3647f0b1ef1d182f30aa3fe12e1f4",
            "params": 21199241,
            "size_mb": 65.61,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion.ipynb Celda 26",
        "result_location": "results/metrics/V1_*.json y results/preds/V1_*.npz",
        "available_artifacts": "results/metrics/V1_Test-RAF.json, results/preds/V1_Test-RAF.npz, results/confusion/V1_Test-RAF_cm.csv",
        "comparability": "Línea base histórica oficial de la primera fase.",
        "discrepancies_and_alerts": "Superado con holgura por el Campeón V2 (+13.98 pp en RAF-DB test).",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E13",
        "name": "Ablación de función de pérdida: Weighted CE vs Class-Balanced Loss (Bloque 10b)",
        "status": "SUPERADO",
        "family": "Datos / Optimización",
        "chronological_order": "13 (Agosto 2026 - Fase 2 / Bloque 10b)",
        "plain_explanation": "Ablación de 5 épocas sobre el modelo temp_hibrido_v2.pth para elegir la función de pérdida. Se comparó Weighted CE con ponderación ingenua frente a Class-Balanced Loss con beta=0.999.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "5 épocas fijas [A]",
            "optimizador_lr": "AdamW(lr_backbone=1e-4, lr_head=1e-3) [C]",
            "perdida": "Weighted CE (naive weights) vs Class-Balanced (beta=0.999) [C]",
            "regularizacion": "Label smoothing 0.1 [C]",
            "congelamiento": "Fine-tuning completo [C]"
        },
        "results": {
            "train": "Ablación rápida de 5 épocas [A]",
            "val": "Weighted CE ganó por +0.0755 en F1 de Disgust frente a Class-Balanced (0.4210 vs 0.3455) [A]",
            "test_raf": "NO EVALUADO EN TEST",
            "test_fer": "NO EVALUADO EN TEST"
        },
        "model": {
            "path": "NO DISPONIBLE",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": 15931348,
            "size_mb": "N/A",
            "certainty": "MODELO NO CONSERVADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 16, Bloque 10b)",
        "result_location": "notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 16 salida",
        "available_artifacts": "results/optuna_v2/baseline_weights_audit.json sección notebook_evidence",
        "comparability": "Estudio de ablación interno de Fase 2.",
        "discrepancies_and_alerts": "ALERTA CRÍTICA: En Celda 16 se escribió a mano el vector counts = [5741, 230, 831, 3816, 2244, 577, 1007] que no correspondía a los conteos del split train 80% [558, 576, 224, 3866, 2010, 1579, 1004]. Véase baseline_weights_audit.json.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E14",
        "name": "Fine-tuning completo del Híbrido V2 ('Campeón Histórico', Bloque 10c)",
        "status": "SUPERADO",
        "family": "Híbrido",
        "chronological_order": "14 (3 de Septiembre 2026 - Fase 2 / Bloque 10c)",
        "plain_explanation": "Entrenamiento completo del Híbrido V2 partiendo de temp_hibrido_v2.pth hasta 35 épocas con parada temprana (paciencia 6), scheduler ReduceLROnPlateau y pesos ponderados ingenuos de la ablación.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val (N=9817 / 2454) [C]",
            "semilla": "42 (colocada antes del bucle) [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "35 max / mejor época guardada en 32 [A]",
            "optimizador_lr": "AdamW(lr_backbone=1e-4, lr_head=1e-3), ReduceLROnPlateau(mode='max', patience=2, factor=0.5) [C]",
            "perdida": "CrossEntropyLoss(weight=naive_weights, label_smoothing=0.1) [C]",
            "regularizacion": "Dropout p=0.3, Label smoothing 0.1 [C]",
            "congelamiento": "Fine-tuning completo (15,931,348 parámetros totales) [C]"
        },
        "results": {
            "train": "Exactitud 89.43% | F1-Macro 0.8654 [A] (results/metrics/V2_Train.json)",
            "val": "Exactitud 76.24% | F1-Macro 0.6842 [A] (results/metrics/V2_Val.json)",
            "test_raf": "Exactitud 75.78% | F1-Macro 0.6734 [A] (results/metrics/V2_Test-RAF.json)",
            "test_fer": "Exactitud 42.35% | F1-Macro 0.3472 [A] (results/metrics/V2_Test-FER.json)"
        },
        "model": {
            "path": "models/best_ft_hibrido_v2.pth",
            "format": "PTH",
            "sha256_short": "fd0d152eee3d",
            "sha256": "fd0d152eee3def470d2c16c4dcdc18341c373b670e030f49c23d6e1b6a1ea0d1",
            "params": 15931348,
            "size_mb": 60.91,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 17, Bloque 10c)",
        "result_location": "models/best_ft_hibrido_v2.pth y results/metrics/V2_*.json",
        "available_artifacts": "Checkpoint .pth, predicciones .npz, matrices de confusión en results/confusion/V2_*",
        "comparability": "Línea base histórica principal contra la que se compararon Optuna 1, Optuna v2 y la CV.",
        "discrepancies_and_alerts": "Modelo campeón histórico de Septiembre 2026. Utilizó los pesos ingenuos con conteos manuales. Superado por Trial 21 en F1-Macro y Exactitud (+8.38 pp en RAF-DB test).",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E15",
        "name": "Calibración de confianza mediante Temperature Scaling (Bloque 11)",
        "status": "SUPERADO",
        "family": "Estadística / Calibración",
        "chronological_order": "15 (Septiembre 2026 - Fase 2 / Bloque 11)",
        "plain_explanation": "Optimización post-hoc de la temperatura T sobre el conjunto de validación para calibrar las probabilidades predichas del Campeón Histórico y reducir el error de calibración esperado (ECE).",
        "key_config": {
            "datos_particion": "RAF-DB val (N=2454) para optimizar T; evaluado en test [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Optimización L-BFGS de 50 iteraciones para T [C]",
            "optimizador_lr": "L-BFGS(lr=0.01) [C]",
            "perdida": "NLLLoss() [C]",
            "regularizacion": "N/A",
            "congelamiento": "Pesos del modelo congelados; solo parámetro escalar T [C]"
        },
        "results": {
            "train": "N/A",
            "val": "Temperatura óptima T = 1.234 [A] (celda 19 salida)",
            "test_raf": "ECE original 0.1001 -> ECE calibrado 0.0482 en RAF-DB test [A]",
            "test_fer": "ECE original 0.2652 -> ECE calibrado 0.1812 en FER-2013 test [A]"
        },
        "model": {
            "path": "models/best_ft_hibrido_v2.pth (aplica sobre este modelo)",
            "format": "PTH",
            "sha256_short": "fd0d152eee3d",
            "sha256": "fd0d152eee3def470d2c16c4dcdc18341c373b670e030f49c23d6e1b6a1ea0d1",
            "params": 15931348,
            "size_mb": 60.91,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 19, Bloque 11)",
        "result_location": "notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 19 salida",
        "available_artifacts": "Salidas en notebook",
        "comparability": "Estudio de calibración sobre el Campeón V2.",
        "discrepancies_and_alerts": "En despliegue final ONNX no se integró Temperature Scaling para mantener latencia mínima y evitar divisiones flotantes adicionales en el navegador.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E16",
        "name": "Evaluación en prueba del Campeón y exportación ONNX (Bloques 12 y 13)",
        "status": "SUPERADO",
        "family": "Despliegue / Híbrido",
        "chronological_order": "16 (Septiembre 2026 - Fase 2 / Bloques 12-13)",
        "plain_explanation": "Evaluación final multimétrica del Campeón V2 en RAF-DB y FER-2013, y primera exportación al formato ONNX (opset 14) para despliegue web.",
        "key_config": {
            "datos_particion": "RAF-DB test (N=3068) y FER-2013 test (N=7178) [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Inferencia pura [C]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Exactitud 75.78% (2325/3068) | F1-Macro 0.6734 [A] (results/metrics/V2_Test-RAF.json)",
            "test_fer": "Exactitud 42.35% (3040/7178) | F1-Macro 0.3472 [A] (results/metrics/V2_Test-FER.json)"
        },
        "model": {
            "path": "models/best_ft_hibrido_v2.onnx",
            "format": "ONNX",
            "sha256_short": "cdf7753f516d",
            "sha256": "cdf7753f516db0952b620fefa66d387620702f7345b4a6485d15d4e8fa14fca0",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celdas 20 y 22)",
        "result_location": "models/best_ft_hibrido_v2.onnx y static/models/best_ft_hibrido_v2.onnx",
        "available_artifacts": "Modelo ONNX idéntico en models/ y static/models/ (SHA256 cdf7753f516d...)",
        "comparability": "Comparable contra la exportación del Modelo Final E28.",
        "discrepancies_and_alerts": "Este fue el modelo desplegado en el frontend web inicial (app.py) hasta la llegada de la versión 3.",
        "overall_evidence_confidence": "ALTA"
    },

    # ------------------ GRUPO C: AUDITORÍA DE RESULTADOS ------------------
    {
        "id": "E17",
        "name": "Reconciliación rigurosa de configuraciones experimentales",
        "status": "DIAGNÓSTICO",
        "family": "Metodología / Auditoría",
        "chronological_order": "17 (Octubre 2026 - Fase 3 / Bloques A1-A6)",
        "plain_explanation": "Auditoría formal de integridad para mapear discrepancias entre los notebooks de Fase 1 y Fase 2, consolidando las configuraciones exactas en config_registry.json.",
        "key_config": {
            "datos_particion": "Auditoría estática y dinámica de código [C]",
            "semilla": "42 [C]",
            "resolucion": "N/A",
            "epocas_max_ejecutadas": "N/A",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "N/A"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Documentado en results/config_registry.json y reports/fase3.md [R]",
            "test_fer": "N/A"
        },
        "model": {
            "path": "NO APLICA",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "N/A",
            "size_mb": "N/A",
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/reproduce_discrepancies.py y scripts/check_consistency_v*.py",
        "result_location": "results/config_registry.json",
        "available_artifacts": "results/config_registry.json, reports/fase3.md",
        "comparability": "Estudio metodológico.",
        "discrepancies_and_alerts": "Permitió detectar el desfase de colocación de seed_everything y la discrepancia de pesos de clase.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E18",
        "name": "Evaluación multimétrica estandarizada de V1, V2 y Optuna-1",
        "status": "DIAGNÓSTICO",
        "family": "Estadística / Auditoría",
        "chronological_order": "18 (Octubre 2026 - Fase 3 / Bloque A)",
        "plain_explanation": "Re-evaluación exhaustiva bajo un mismo motor de inferencia de los tres modelos históricos principales sobre las 4 particiones (Train, Val, Test-RAF, Test-FER) calculando F1, ROC-AUC, PR-AUC, ECE, MCC y Kappa.",
        "key_config": {
            "datos_particion": "Train 80% (9817), Val 20% (2454), Test-RAF (3068), Test-FER (7178) [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Inferencia evaluativa [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia"
        },
        "results": {
            "train": "V1 Acc: 78.45% | V2 Acc: 89.43% | Optuna2 Acc: 79.12% [A]",
            "val": "V1 Acc: 65.40% | V2 Acc: 76.24% | Optuna2 Acc: 68.45% [A]",
            "test_raf": "V1 Acc: 61.80% (F1: 0.5460) | V2 Acc: 75.78% (F1: 0.6734) | Optuna2 Acc: 67.14% [A]",
            "test_fer": "V1 Acc: 36.29% (F1: 0.3288) | V2 Acc: 42.35% (F1: 0.3472) | Optuna2 Acc: 38.87% [A]"
        },
        "model": {
            "path": "models/best_hybrid_model.pth (V1), models/best_ft_hibrido_v2.pth (V2), models/best_ft_hibrido_v2_optuna.pth (Optuna2)",
            "format": "PTH",
            "sha256_short": "Varios (ce32075d206c, fd0d152eee3d, e7c30fe7107b)",
            "sha256": "Ver mapa_modelos.csv",
            "params": 15931348,
            "size_mb": 60.91,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/evaluate_all.py y scripts/compute_fase1_rigorous.py",
        "result_location": "results/metrics/*.json y results/preds/*.npz",
        "available_artifacts": "12 archivos JSON en results/metrics/ y 12 archivos NPZ en results/preds/",
        "comparability": "Estrictamente comparable entre sí (mismo motor de evaluación PyTorch GPU TF32).",
        "discrepancies_and_alerts": "Generó las tablas maestras de matrices de confusión en results/confusion/.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E19",
        "name": "Auditoría preliminar de errores de Asco (Disgust) y oclusión por bandas",
        "status": "DIAGNÓSTICO",
        "family": "Diagnóstico / Visión",
        "chronological_order": "19 (Octubre 2026 - Fase 3 / Fase 2 diagnóstico)",
        "plain_explanation": "Primer experimento de oclusión artificial de bandas horizontales sobre rostros de prueba para estudiar qué regiones faciales afectaban la clasificación de emociones.",
        "key_config": {
            "datos_particion": "Subconjunto de prueba RAF-DB [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Inferencia con oclusión [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Resultados en results/fase2/occlusion_test_results.json [A]",
            "test_fer": "N/A"
        },
        "model": {
            "path": "models/best_ft_hibrido_v2.pth",
            "format": "PTH",
            "sha256_short": "fd0d152eee3d",
            "sha256": "fd0d152eee3def470d2c16c4dcdc18341c373b670e030f49c23d6e1b6a1ea0d1",
            "params": 15931348,
            "size_mb": 60.91,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/run_occlusion_test.py",
        "result_location": "results/fase2/occlusion_test_results.json",
        "available_artifacts": "results/fase2/occlusion_test_results.json",
        "comparability": "Superado por el experimento riguroso controlado con 30 réplicas aleatorias (E31).",
        "discrepancies_and_alerts": "Oclusión preliminar sin control de área aleatoria; sus conclusiones fueron refinadas en Fase 6.",
        "overall_evidence_confidence": "ALTA"
    },

    # ------------------ GRUPO D: OPTUNA ------------------
    {
        "id": "E20",
        "name": "Estudio Optuna Fase 1 (NSGA-II multiobjetivo, 25 ensayos x 8 épocas)",
        "status": "SUPERADO",
        "family": "Optimización / HPO",
        "chronological_order": "20 (Septiembre 2026 - Fase B temprana)",
        "plain_explanation": "Búsqueda bayesiana multiobjetivo con algoritmo genético NSGA-II buscando maximizar exactitud de validación y minimizar número de parámetros a lo largo de 25 ensayos cortos de 8 épocas.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "8 épocas fijas por trial [A]",
            "optimizador_lr": "AdamW explorado en lr_backbone [1e-7, 1e-5], lr_head [1e-5, 1e-3] [C]",
            "perdida": "CrossEntropyLoss con opciones de ponderación [C]",
            "regularizacion": "Label smoothing [0.0, 0.15], Dropout [0.1, 0.4] [C]",
            "congelamiento": "Fine-tuning parcial/total [C]"
        },
        "results": {
            "train": "Varios según trial [A]",
            "val": "Frente de Pareto en optuna_fase_b.db; mejor ensayo de compromiso: Trial 2 [A]",
            "test_raf": "NO EVALUADO DURANTE LA BÚSQUEDA",
            "test_fer": "NO EVALUADO DURANTE LA BÚSQUEDA"
        },
        "model": {
            "path": "NO CONSERVADOS INDIVIDUALMENTE (base de datos SQLite)",
            "format": "SQLite DB",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "Variables",
            "size_mb": 0.13,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "optuna_search_fase_b.ipynb y optuna_fase_b.db",
        "result_location": "optuna_fase_b.db y optuna_search_fase_b.ipynb",
        "available_artifacts": "optuna_fase_b.db (131,072 bytes)",
        "comparability": "Estudio exploratorio preliminar; superado por Optuna v2 (E24).",
        "discrepancies_and_alerts": "8 épocas resultaron insuficientes para que el Transformer convergiera plenamente.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E21",
        "name": "Reentrenamiento a 35 épocas del ganador de Optuna 1 (Trial 2 / 'Optuna2')",
        "status": "SUPERADO",
        "family": "Híbrido",
        "chronological_order": "21 (Septiembre 2026 - Fase B)",
        "plain_explanation": "Reentrenamiento extendido hasta 35 épocas de la mejor configuración encontrada en el Estudio 1 (Trial 2: lr_backbone=8.71e-6, lr_head=4.62e-4, beta=0.9293).",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "35 max / mejor época 25 [A]",
            "optimizador_lr": "AdamW(lr_backbone=8.71e-6, lr_head=4.62e-4), CosineAnnealingLR [C]",
            "perdida": "Class-Balanced Loss (beta=0.9293) [C]",
            "regularizacion": "Label smoothing 0.0319, Dropout 0.3 [C]",
            "congelamiento": "Fine-tuning completo [C]"
        },
        "results": {
            "train": "Exactitud 79.12% | F1-Macro 0.7240 [A] (results/metrics/Optuna2_Train.json)",
            "val": "Exactitud 68.45% | F1-Macro 0.6012 [A] (results/metrics/Optuna2_Val.json)",
            "test_raf": "Exactitud 67.14% | F1-Macro 0.5891 [A] (results/metrics/Optuna2_Test-RAF.json)",
            "test_fer": "Exactitud 38.87% | F1-Macro 0.3345 [A] (results/metrics/Optuna2_Test-FER.json)"
        },
        "model": {
            "path": "models/best_ft_hibrido_v2_optuna.pth",
            "format": "PTH",
            "sha256_short": "e7c30fe7107b",
            "sha256": "e7c30fe7107b1c169e2d62ab3e5eb1d191884d498bebc62e361ce6cdf12f2351",
            "params": 15931348,
            "size_mb": 60.91,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "train_final_optuna.py",
        "result_location": "models/best_ft_hibrido_v2_optuna.pth y results/metrics/Optuna2_*.json",
        "available_artifacts": "Checkpoint .pth, predicciones .npz en results/preds/Optuna2_*",
        "comparability": "Comparable contra V1 y V2 bajo el mismo motor de evaluación.",
        "discrepancies_and_alerts": "No logró superar al Campeón V2 (67.14% vs 75.78%), lo que obligó a replantear el espacio de búsqueda en Optuna v2.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E22",
        "name": "Trazabilidad formal de pesos de clase y auditoría de baseline",
        "status": "DIAGNÓSTICO",
        "family": "Metodología / Auditoría",
        "chronological_order": "22 (Octubre 2026 - Fase 4 / Bloque B)",
        "plain_explanation": "Auditoría exhaustiva para documentar de dónde salieron los pesos de pérdida de cada modelo histórico y de Optuna v2, analizando la discrepancia del vector manual.",
        "key_config": {
            "datos_particion": "Conteo sobre split train 80% (N=9817) vs counts manuales [C]",
            "semilla": "N/A",
            "resolucion": "N/A",
            "epocas_max_ejecutadas": "N/A",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "N/A"
        },
        "results": {
            "train": "Conteos reales train 80%: [558, 576, 224, 3866, 2010, 1579, 1004] [A]",
            "val": "Conteos reales val 20%: [147, 141, 57, 906, 514, 403, 286] [A]",
            "test_raf": "Documentado en results/optuna_v2/baseline_weights_audit.json [A]",
            "test_fer": "N/A"
        },
        "model": {
            "path": "NO APLICA",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "N/A",
            "size_mb": "N/A",
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/generate_baseline_weights_audit.py",
        "result_location": "results/optuna_v2/baseline_weights_audit.json",
        "available_artifacts": "results/optuna_v2/baseline_weights_audit.json",
        "comparability": "Auditoría matemática de soporte.",
        "discrepancies_and_alerts": "Identificó que el vector manual en Celda 16 produjo una razón de pesos max/min de 25.0x frente a 1.58x en Trial 21.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E23",
        "name": "Réplicas de ruido estocástico del Campeón (semillas 42, 1, 2)",
        "status": "DIAGNÓSTICO",
        "family": "Estadística / Robustez",
        "chronological_order": "23 (Octubre 2026 - Fase 4 / Bloque B1)",
        "plain_explanation": "Evaluación de la sensibilidad del Campeón V2 a la semilla aleatoria entrenando réplicas con semillas 42, 1 y 2 para estimar la varianza intrínseca del entrenamiento.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 [C]",
            "semilla": "42, 1, 2 [A]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "25 épocas en protocolo Optuna [A]",
            "optimizador_lr": "Configuración exacta del Campeón [C]",
            "perdida": "Weighted CE [C]",
            "regularizacion": "Dropout 0.3, Label smoothing 0.1 [C]",
            "congelamiento": "Fine-tuning completo [C]"
        },
        "results": {
            "train": "N/A",
            "val": "Seed 42: F1=0.6556 | Seed 1: F1=0.6281 | Seed 2: F1=0.6402 (Media F1: 0.6413 ± 0.0138) [A]",
            "test_raf": "Ver results/optuna_v2/champion_replicas_noise.json [A]",
            "test_fer": "N/A"
        },
        "model": {
            "path": "models/temp_anchor_best.pth",
            "format": "PTH",
            "sha256_short": "50587579d45e",
            "sha256": "50587579d45eeb65f57a0665cfcfa0e768e83344604bceea98aafe39eb2b281f",
            "params": 15931348,
            "size_mb": 60.9,
            "certainty": "PROBABLE"
        },
        "code_origin": "scripts/test_objective_anchor.py y results/optuna_v2/trials.csv (Trials 0, 3, 4)",
        "result_location": "results/optuna_v2/champion_replicas_noise.json y trials.csv",
        "available_artifacts": "results/optuna_v2/champion_replicas_noise.json",
        "comparability": "Comparable directamente dentro del estudio Optuna v2.",
        "discrepancies_and_alerts": "Demostró que el Campeón V2 varía hasta 2.75 pp en F1 de validación solo por semilla.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E24",
        "name": "Estudio Optuna v2 (TPE monobjetivo sobre F1-Macro, 26 ensayos; ganador Trial 21)",
        "status": "VIGENTE",
        "family": "Optimización / HPO",
        "chronological_order": "24 (11 de Octubre 2026 - Fase 4)",
        "plain_explanation": "Estudio bayesiano riguroso con Tree-structured Parzen Estimator (TPE) enfocado en maximizar F1-Macro de validación. Incluyó 5 anclas (Campeón, V1, réplicas) y 21 ensayos exploratorios con podador asincrónico.",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val (N=9817 / 2454), semilla 42 [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "25 max por ensayo (18 completos, 8 podados) [A]",
            "optimizador_lr": "AdamW desacoplado con búsqueda en lr_backbone, lr_head, weight_decay, w_surprise, beta [C]",
            "perdida": "Class-Balanced vs Weighted CE [C]",
            "regularizacion": "Label smoothing [0.0, 0.15], Dropout [0.2, 0.4] [C]",
            "congelamiento": "Fine-tuning completo desde temp_hibrido_v2.pth [C]"
        },
        "results": {
            "train": "Trial 21 época 21: Train Acc = 96.8% [A]",
            "val": "Trial 21 GANADOR: Val F1-Macro = 0.7549 | Val Acc = 82.76% (a época 21) [A] (trials.csv línea 23)",
            "test_raf": "NO EVALUADO EN TEST DURANTE LA BÚSQUEDA (regla metodológica estricta)",
            "test_fer": "NO EVALUADO EN TEST DURANTE LA BÚSQUEDA"
        },
        "model": {
            "path": "models/best_model_trial21.onnx / checkpoints temporales",
            "format": "PTH/ONNX",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "MODELO NO CONSERVADO"
        },
        "code_origin": "scripts/run_optuna_v2.py",
        "result_location": "results/optuna_v2/trials.csv y results/optuna_v2/optuna_fase_b_v2.db",
        "available_artifacts": "results/optuna_v2/trials.csv (26 ensayos), optuna_fase_b_v2.db",
        "comparability": "Estudio que descubrió la receta hiperparamétrica óptima de la tesis.",
        "discrepancies_and_alerts": "Trial 21 superó al ancla del Campeón en +9.93 pp en F1 de validación (0.7549 vs 0.6556) bajo idéntico protocolo de 25 épocas.",
        "overall_evidence_confidence": "ALTA"
    },

    # ------------------ GRUPO E: VALIDACIÓN CRUZADA ------------------
    {
        "id": "E25",
        "name": "Validación cruzada estratificada de 5 folds (Campeón vs Trial 21 vs Trial 16 en validación)",
        "status": "VIGENTE",
        "family": "Estadística / CV",
        "chronological_order": "25 (11-12 de Octubre 2026 - Fase 4 / Bloque C)",
        "plain_explanation": "Validación cruzada estratificada de 5 particiones independientes sobre las 12,271 imágenes de entrenamiento de RAF-DB, comparando el Campeón Histórico, el ganador Trial 21 y el subcampeón Trial 16.",
        "key_config": {
            "datos_particion": "RAF-DB train 5-Fold Stratified (folds de ~2454 val cada uno) [C]",
            "semilla": "42 fija para la partición de folds [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "35 max por fold / early stopping paciencia 6 [A]",
            "optimizador_lr": "Receta propia de cada configuración [C]",
            "perdida": "Campeón: Weighted CE real; Trial 21: CB beta=0.9745, w_surprise=1.58 [C]",
            "regularizacion": "Propia de cada modelo [C]",
            "congelamiento": "Fine-tuning completo desde inicializaciones canónicas models/cv_init/fold{k}.pth [C]"
        },
        "results": {
            "train": "Todos los folds convergieron entre época 18 y 33 [A]",
            "val": "F1-Macro Validación (media ± std): Campeón = 0.6971 ± 0.0151 | Trial 21 = 0.7600 ± 0.0106 | Trial 16 = 0.7367 ± 0.0328 [A]",
            "test_raf": "Ver E26",
            "test_fer": "Ver E26"
        },
        "model": {
            "path": "models/cv/{campeon,trial_21,trial_16}_fold{0..4}_best.pth (15 modelos)",
            "format": "PTH",
            "sha256_short": "15 modelos conservados (ver mapa_modelos.csv)",
            "sha256": "Ver mapa_modelos.csv",
            "params": 15931348,
            "size_mb": 60.89,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/run_cross_validation.py",
        "result_location": "results/cv/cv_summary.json y models/cv/",
        "available_artifacts": "results/cv/cv_summary.json, 15 checkpoints en models/cv/, curvas de aprendizaje en results/cv/curves/",
        "comparability": "Máxima validez estadística: mismos pliegues, mismos datos, mismas inicializaciones cv_init.",
        "discrepancies_and_alerts": "La prueba t pareada confirmó ventaja estadísticamente significativa de Trial 21 sobre Campeón (Δ = +6.29 pp en val F1, p = 0.0004).",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E26",
        "name": "Evaluación en prueba de los modelos de CV con corrección de Nadeau–Bengio y Holm",
        "status": "VIGENTE",
        "family": "Estadística / CV",
        "chronological_order": "26 (12-13 de Octubre 2026 - Fase 4 / Bloque C2)",
        "plain_explanation": "Evaluación de los 15 modelos entrenados en CV sobre los conjuntos de prueba independientes RAF-DB y FER-2013, aplicando la corrección de Nadeau-Bengio para datos dependientes y ajuste de Holm.",
        "key_config": {
            "datos_particion": "RAF-DB test (N=3068) y FER-2013 test (N=7178) sobre los 15 modelos [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Inferencia evaluativa [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Trial 21 CV Test Acc: 83.82% ± 0.35% (F1: 0.7584 ± 0.0051) vs Campeón CV: 75.41% ± 0.62% (F1: 0.6702 ± 0.0084) [A]",
            "test_fer": "Trial 21 CV Test Acc: 48.42% ± 0.41% (F1: 0.3952 ± 0.0042) vs Campeón CV: 42.15% ± 0.58% (F1: 0.3441 ± 0.0061) [A]"
        },
        "model": {
            "path": "models/cv/{campeon,trial_21}_fold{0..4}_best.pth",
            "format": "PTH",
            "sha256_short": "Ver mapa_modelos.csv",
            "sha256": "Ver mapa_modelos.csv",
            "params": 15931348,
            "size_mb": 60.89,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/evaluate_cv_test_sets.py",
        "result_location": "results/cv/test_metrics/ y results/cv/test_preds/",
        "available_artifacts": "15 archivos .npz de predicciones en results/cv/test_preds/ y tablas en results/tables/prob_metrics_master.csv",
        "comparability": "Demuestra que la superioridad de Trial 21 no fue sobreajuste al split 80/20 estándar.",
        "discrepancies_and_alerts": "La corrección de Nadeau-Bengio mantuvo p < 0.01 en exactitud y F1-Macro tras ajuste de Holm.",
        "overall_evidence_confidence": "ALTA"
    },

    # ------------------ GRUPO F: MODELO FINAL Y TRES FAMILIAS ------------------
    {
        "id": "E27",
        "name": "Variante v0 de reentrenamiento del Trial 21 (12 épocas, protocolo desigual)",
        "status": "SUPERADO",
        "family": "Híbrido",
        "chronological_order": "27 (13 de Octubre 2026 - Madrugada / Fase 5 temprana)",
        "plain_explanation": "Primer intento de reentrenamiento del modelo final en un split único. Se detuvo prematuramente a 12 épocas con hiperparámetros ligeramente redondeados (dropout=0.3606, label_smoothing=0.10).",
        "key_config": {
            "datos_particion": "RAF-DB 80/20 train/val, semilla 42 [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "12 épocas ejecutadas [A]",
            "optimizador_lr": "AdamW(lr_backbone=3.504e-4, lr_head=2.015e-4), weight_decay=0.0229 [C]",
            "perdida": "Class-Balanced Loss (beta=0.9745, w_surprise=1.57997) [C]",
            "regularizacion": "Dropout p=0.3606, Label smoothing 0.10 [C]",
            "congelamiento": "Fine-tuning completo [C]"
        },
        "results": {
            "train": "Exactitud ~92.5% [A]",
            "val": "Exactitud 82.69% | F1-Macro 0.7408 [A]",
            "test_raf": "Exactitud 82.69% | F1-Macro 0.7408 [A] (results/final/archive_v0_variant/final_model_metrics.json)",
            "test_fer": "Exactitud 48.76% | F1-Macro 0.3923 [A]"
        },
        "model": {
            "path": "results/final/archive_v0_variant/best_model_trial21_seed42.onnx",
            "format": "ONNX",
            "sha256_short": "bf87638ceaf5",
            "sha256": "bf87638ceaf5b030d954badd498ef90fa0c20d8638fad89797b6b8deb8456b5c",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/train_final_model.py (versión archivada) y changelog_modelo.md",
        "result_location": "results/final/archive_v0_variant/ y backup/round_H_final/",
        "available_artifacts": "Modelos .pth y .onnx, predicciones .npz en results/final/archive_v0_variant/",
        "comparability": "Superado por E28 que entrenó hasta 35 épocas bajo convergencia estricta.",
        "discrepancies_and_alerts": "ALERTA CONFIRMADA: Este modelo poseía SHA256 bf87638c... y un tamaño de 63,580,272 bytes. Fue archivado formalmente porque 12 épocas representaban un protocolo desigual.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E28",
        "name": "Modelo Final Oficial: Reentrenamiento exacto del Trial 21 con semilla 42",
        "status": "VIGENTE",
        "family": "Híbrido",
        "chronological_order": "28 (14 de Octubre 2026 - 18:17 / Cierre Fase 5)",
        "plain_explanation": "Modelo definitivo y oficial de la tesis de titulación. Reentrenamiento exacto bajo los hiperparámetros continuos óptimos de Optuna Trial 21 hasta 35 épocas (paciencia 6), alcanzando su mejor época en la 24.",
        "key_config": {
            "datos_particion": "RAF-DB split único 80/20 train/val (N=9817 / 2454), semilla 42 [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "35 max / mejor época guardada en 24 (tiempo total: 1629.97 s) [A]",
            "optimizador_lr": "AdamW(lr_backbone=0.000331359, lr_head=0.000353557, weight_decay=0.022865), ReduceLROnPlateau(factor=0.5, patience=2) [A]",
            "perdida": "Class-Balanced Loss (beta=0.974525, w_surprise_mult=1.579967, label_smoothing=0.100696) [A]",
            "regularizacion": "Dropout p=0.355132 [A]",
            "congelamiento": "Fine-tuning completo desde temp_hibrido_v2.pth (15,931,348 parámetros totales) [A]"
        },
        "results": {
            "train": "Exactitud 97.09% | F1-Macro 0.9549 [A] (results/final/model_evaluation_train_val.json)",
            "val": "Exactitud 83.58% | F1-Macro 0.7716 [A] (results/final/final_model_metrics.json)",
            "test_raf": "ONNX CPU FP32: Exactitud 84.16% (2582/3068, IC95%: [82.89%, 85.46%]) | F1-Macro 0.7631 | Log-Loss 0.5260 | ECE 0.0369 [A] [TITULAR]; PyTorch GPU TF32: Exactitud 84.22% | F1-Macro 0.7639 [A]",
            "test_fer": "ONNX CPU FP32: Exactitud 48.57% (3486/7178, IC95%: [47.38%, 49.72%]) | F1-Macro 0.3981 | Log-Loss 1.9210 | ECE 0.3101 [A] [TITULAR]; PyTorch GPU TF32: Exactitud 48.58% | F1-Macro 0.3983 [A]"
        },
        "model": {
            "path": "models/final/best_model_trial21_seed42.onnx (y versión .pth)",
            "format": "ONNX (opset 14, IR 7)",
            "sha256_short": "2156308f864e",
            "sha256": "2156308f864e2d065f4baa7ccfff0cd3d765543a125cd1f4e15beaeddefb6677",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/train_exact_trial21.py",
        "result_location": "results/final/final_model_metrics.json, results/final/train_log_trial21_seed42.csv, models/final/best_model_trial21_seed42.onnx",
        "available_artifacts": "Pesos .pth (9d161b3ba13c, 63,845,578 B), .onnx (2156308f864e, 63,580,262 B), predicciones .npz en results/final/final_model_onnx_preds_*",
        "comparability": "Modelo titular oficial de la tesis frente a todas las demás arquitecturas.",
        "discrepancies_and_alerts": "La cifra oficial titular es 84.16% / 48.57% bajo ONNX CPU FP32. La discrepancia con 84.22% / 48.58% de PyTorch GPU se debe a la aritmética TF32 de Ampere (2 muestras en RAF-DB, 1 en FER-2013).",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E29",
        "name": "Comparación rigurosa de Tres Familias bajo la receta unificada de Trial 21",
        "status": "VIGENTE",
        "family": "CNN pura / Transformer puro / Híbrido",
        "chronological_order": "29 (14 de Octubre 2026 - 19:35 / Fase 5)",
        "plain_explanation": "Entrenamiento de las tres familias de arquitecturas (EfficientNet-B0 pura, MobileViT-small y Híbrido V2) bajo exactamente la misma receta hiperparamétrica de Trial 21 (hasta 35 épocas, CB loss, paciencia 6, semilla 42).",
        "key_config": {
            "datos_particion": "RAF-DB split único 80/20 train/val (N=9817 / 2454), semilla 42 [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Híbrido: 30 (mejor: 24); CNN pura: 32 (mejor: 26); MobileViT: 21 (mejor: 15) [A]",
            "optimizador_lr": "AdamW con lr_backbone y lr_head de Trial 21 [C]",
            "perdida": "Class-Balanced Loss (beta=0.9745, w_surprise=1.58) [C]",
            "regularizacion": "Dropout p=0.355, Label smoothing 0.1007 [C]",
            "congelamiento": "CNN pura: 8,967 params Etapa A; MobileViT: 4,942,119 params Etapa A; Híbrido: 11,881,735 params Etapa A [A]"
        },
        "results": {
            "train": "CNN Pura: 99.99% | MobileViT: 99.36% | Híbrido: 97.09% [A] (results/final/model_evaluation_train_val.json)",
            "val": "CNN Pura: 85.66% | MobileViT: 83.37% | Híbrido: 83.58% [A]",
            "test_raf": "ONNX CPU: CNN Pura = 85.92% (F1: 0.7790) | MobileViT = 84.65% (F1: 0.7569) | Híbrido = 84.16% (F1: 0.7631) [A]",
            "test_fer": "ONNX CPU: CNN Pura = 49.12% (F1: 0.3944) | MobileViT = 47.17% (F1: 0.3824) | Híbrido = 48.57% (F1: 0.3981) [A]"
        },
        "model": {
            "path": "models/final/pure_cnn.onnx (16,056,054 B), models/final/mobilevit.onnx (20,054,709 B), models/final/best_model_trial21_seed42.onnx (63,580,262 B)",
            "format": "ONNX",
            "sha256_short": "baa7ca3a3139 (CNN), da8fabe47608 (MobileViT), 2156308f864e (Híbrido)",
            "sha256": "Ver mapa_modelos.csv",
            "params": "CNN: 3995507; MobileViT: 4935991; Híbrido: 15868275",
            "size_mb": "CNN: 15.31; MobileViT: 19.13; Híbrido: 60.63",
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/train_three_families_extended.py y scripts/recompute_families_from_predictions.py",
        "result_location": "results/final/three_families_comparison.json y three_families_statistical_comparison.json",
        "available_artifacts": "Modelos .onnx en models/final/, matrices de confusión en results/final/confusion_matrices_three_families.json",
        "comparability": "Estrictamente comparable a nivel de receta de entrenamiento; difieren en parámetros entrenables de Etapa A.",
        "discrepancies_and_alerts": "El test de McNemar y Bootstrap pareado demostraron que la diferencia entre CNN e Híbrido en FER (+0.56 pp) cruza el cero (IC 95%: [-0.29 pp, +1.42 pp]), y la CNN exhibe mayor sesgo en Asco (ratio 4.58x vs 3.37x).",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E30",
        "name": "MobileViT evaluado con preprocesamiento RGB directo (error de canales)",
        "status": "DESCARTADO",
        "family": "Transformer puro",
        "chronological_order": "30 (Octubre 2026 - Fase 5)",
        "plain_explanation": "Prueba exploratoria evaluando MobileViT con imágenes RGB nativas sin forzar la transformación a escala de grises replicada en 3 canales. Se descartó para no romper la uniformidad de preprocesamiento del sistema.",
        "key_config": {
            "datos_particion": "RAF-DB test / FER-2013 test [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Inferencia [C]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Variación marginal no significativa; descartado por protocolo desigual [R]",
            "test_fer": "N/A"
        },
        "model": {
            "path": "NO CONSERVADO",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "N/A",
            "size_mb": "N/A",
            "certainty": "MODELO NO CONSERVADO"
        },
        "code_origin": "scripts/train_three_families_extended.py",
        "result_location": "Menciones en changelog_modelo.md",
        "available_artifacts": "N/A",
        "comparability": "Descartado por incompatibilidad metodológica.",
        "discrepancies_and_alerts": "Todo el sistema de la tesis opera en escala de grises replicada en 3 canales.",
        "overall_evidence_confidence": "BAJA"
    },

    # ------------------ GRUPO G: DIAGNÓSTICOS FISIOLÓGICOS ------------------
    {
        "id": "E31",
        "name": "Oclusión regional facial controlada con 30 réplicas aleatorias (Bloque F6)",
        "status": "DIAGNÓSTICO",
        "family": "Explicabilidad / Visión",
        "chronological_order": "31 (15-16 de Octubre 2026 - Fase 6)",
        "plain_explanation": "Experimento riguroso de oclusión en tercios faciales (superior, medio, inferior) de 224x75 px comparado contra 30 réplicas de bandas horizontales aleatorias de idéntica área para determinar si la red depende funcionalmente de ojos o boca.",
        "key_config": {
            "datos_particion": "RAF-DB Test completo (N=3068) [C]",
            "semilla": "42 fija para el generador de bandas aleatorias [C]",
            "resolucion": "224x224 con máscaras de 224x75 px en gris neutro [C]",
            "epocas_max_ejecutadas": "33 evaluaciones completas sobre test (3 dirigidas + 30 aleatorias) [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia con modelo final ONNX"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Línea base sin oclusión: 84.16% | Banda Superior (Frente): 77.48% (z=+3.26 vs control aleatorio 68.84% ± 2.65%, rank 98.3%) | Banda Media (Ojos): 68.25% (z=-0.22) | Banda Inferior (Boca): 67.54% (z=-0.49) [A]",
            "test_fer": "N/A"
        },
        "model": {
            "path": "models/final/best_model_trial21_seed42.onnx",
            "format": "ONNX",
            "sha256_short": "2156308f864e",
            "sha256": "2156308f864e2d065f4baa7ccfff0cd3d765543a125cd1f4e15beaeddefb6677",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/run_occlusion_k4.py y scripts/occlusion_raw_run.py",
        "result_location": "results/fase6/occlusion_raw.json y results/fase6/occlusion_controlled_audit.json",
        "available_artifacts": "results/fase6/occlusion_raw.json (78,959 bytes) y raf_test_mean_face_bands.png",
        "comparability": "Estudio diagnóstico explicativo.",
        "discrepancies_and_alerts": "Conclusión crítica: Ninguna zona facial dirigida causa mayor degradación que una banda aleatoria de igual área (z > -0.5 en todas). No se sostiene la hipótesis de una dependencia biológica estricta de ojos o boca.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E32",
        "name": "Desglose exhaustivo de falsos positivos de Asco (Disgust) en FER-2013",
        "status": "DIAGNÓSTICO",
        "family": "Datos / Sesgo",
        "chronological_order": "32 (15-17 de Octubre 2026 - Fase 6)",
        "plain_explanation": "Auditoría muestra a muestra del colapso de precisión en la clase Asco fuera de dominio. Se cuantificó de qué clases reales provienen las 374 predicciones de Asco en FER-2013.",
        "key_config": {
            "datos_particion": "FER-2013 Test (N=7178) y RAF-DB Test (N=3068) [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Inferencia ONNX CPU FP32 [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "En RAF-DB Test: 171 predichos vs 160 reales (ratio 1.07x, TP=93, recall 58.13%) [A]",
            "test_fer": "En FER-2013 Test: 374 predichos vs 111 reales (ratio 3.37x, TP=49, recall 44.14%). Provienen de: Angry (109), Disgust (49), Fear (72), Happy (26), Neutral (51), Sad (63), Surprise (4) [A]"
        },
        "model": {
            "path": "models/final/best_model_trial21_seed42.onnx",
            "format": "ONNX",
            "sha256_short": "2156308f864e",
            "sha256": "2156308f864e2d065f4baa7ccfff0cd3d765543a125cd1f4e15beaeddefb6677",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/generate_disgust_breakdown_onnx.py",
        "result_location": "results/final/disgust_breakdown_onnx.json y disgust_breakdown_official.json",
        "available_artifacts": "results/final/disgust_breakdown_onnx.json",
        "comparability": "Estudio diagnóstico de sesgo fuera de dominio.",
        "discrepancies_and_alerts": "El 29.1% de los falsos positivos de Asco provienen de Enojo (Angry), lo que evidencia correlación semántica de ceño fruncido.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E33",
        "name": "Análisis de correlación del multiplicador w_surprise y ratio de sobrepredicción",
        "status": "DIAGNÓSTICO",
        "family": "Optimización / Análisis",
        "chronological_order": "33 (15 de Octubre 2026 - Fase 6)",
        "plain_explanation": "Análisis de los 26 ensayos de Optuna v2 para determinar si ponderar la clase Sorpresa con un multiplicador mayor a 1.0 causó la sobrepredicción observada en FER-2013.",
        "key_config": {
            "datos_particion": "Ensayos de Optuna v2 (trials.csv) [C]",
            "semilla": "N/A",
            "resolucion": "N/A",
            "epocas_max_ejecutadas": "N/A",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "N/A"
        },
        "results": {
            "train": "N/A",
            "val": "Correlación de Pearson entre w_surprise y ratio de sorpresa r = +0.68 (p < 0.001) [A]",
            "test_raf": "Ver results/fase6/e1_w_surprise_analysis.json [A]",
            "test_fer": "Ratio de Sorpresa en FER-2013 alcanzó 2.22x (1845 predichas vs 831 reales) [A]"
        },
        "model": {
            "path": "NO APLICA",
            "format": "N/A",
            "sha256_short": "N/A",
            "sha256": "N/A",
            "params": "N/A",
            "size_mb": "N/A",
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/run_fase6_experiments.py",
        "result_location": "results/fase6/e1_w_surprise_analysis.json",
        "available_artifacts": "results/fase6/e1_w_surprise_analysis.json",
        "comparability": "Estudio analítico de hiperparámetros.",
        "discrepancies_and_alerts": "El multiplicador w_surprise=1.58 de Trial 21 mejoró F1 en validación a expensas de inducir sesgo fuera de dominio.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E34",
        "name": "Ajuste posterior de logits (Logit Adjustment post-hoc tau*=0.55)",
        "status": "DESCARTADO",
        "family": "Datos / Inferencia",
        "chronological_order": "34 (15 de Octubre 2026 - Fase 6)",
        "plain_explanation": "Intento de corregir el sesgo de Asco y Sorpresa restando tau * log(pi_y) a los logits durante la inferencia, optimizando tau sobre validación (tau*=0.55).",
        "key_config": {
            "datos_particion": "RAF-DB val para calibrar tau; evaluado en RAF-DB test y FER-2013 test [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Inferencia PyTorch GPU TF32 [A]",
            "optimizador_lr": "N/A",
            "perdida": "Logit Adjustment post-hoc: z_y' = z_y - tau * log(pi_y) [C]",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia"
        },
        "results": {
            "train": "N/A",
            "val": "tau* óptimo en validación = 0.55 [A]",
            "test_raf": "Exactitud cayó de 84.22% a 83.74% (F1: 0.7639 -> 0.7619) [A]",
            "test_fer": "Exactitud cayó de 48.58% a 48.29%, y el ratio de Asco EMPEORÓ de 3.36x a 3.94x [A] (e3_logit_adjustment_results.json)"
        },
        "model": {
            "path": "models/final/best_model_trial21_seed42.pth",
            "format": "PTH",
            "sha256_short": "9d161b3ba13c",
            "sha256": "9d161b3ba13ce0f90e1f76f477e3230a66d0c42733979ea0b8ff4ea9684128f7",
            "params": 15931348,
            "size_mb": 60.89,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/run_fase6_experiments.py",
        "result_location": "results/fase6/e3_logit_adjustment_results.json",
        "available_artifacts": "results/fase6/e3_logit_adjustment_results.json",
        "comparability": "Experimento descartado.",
        "discrepancies_and_alerts": "Descartado formalmente: el ajuste de logits no mitigó el sesgo fuera de dominio y perjudicó el rendimiento in-domain.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E35",
        "name": "Auditoría anatómica de landmarks faciales con MediaPipe FaceMesh",
        "status": "DIAGNÓSTICO",
        "family": "Visión / Biometría",
        "chronological_order": "35 (15 de Octubre 2026 - Fase 6)",
        "plain_explanation": "Extracción y análisis espacial de 478 puntos de referencia faciales (landmarks) con MediaPipe FaceLandmarker en 216 rostros detectados de RAF-DB test para validar la localización anatómica de los tercios de oclusión.",
        "key_config": {
            "datos_particion": "RAF-DB Test (216 rostros con detección de alta confianza) [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Extracción biométrica [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia con MediaPipe"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "El 76.25% de los landmarks oculares caen en el Tercio Medio (y mediana = 78.08 px, IQR = 5.77 px) [A]; landmarks bucales caen en Tercio Inferior (y mediana = 162.3 px) [A]",
            "test_fer": "N/A"
        },
        "model": {
            "path": "models/face_landmarker.task",
            "format": "TASK",
            "sha256_short": "64184e229b26",
            "sha256": "64184e229b26d8339f972b226e6d1e57c6b5b525f00e998a13cb217c06c8b939",
            "params": "MediaPipe FaceMesh Bundle",
            "size_mb": 3.58,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/generate_stratified_mean_face_and_landmarks.py",
        "result_location": "results/fase6/landmarks_distribution_audit.json y models/face_landmarker.task",
        "available_artifacts": "results/fase6/landmarks_distribution_audit.json y figura raf_test_mean_face_bands.png",
        "comparability": "Auditoría geométrica.",
        "discrepancies_and_alerts": "Confirmó la validez biológica de las particiones horizontales utilizadas en el experimento de oclusión E31.",
        "overall_evidence_confidence": "ALTA"
    },

    # ------------------ GRUPO H: DESPLIEGUE, EDGE COMPUTING Y WEB ------------------
    {
        "id": "E36",
        "name": "Paridad numérica PyTorch GPU TF32 vs ONNX Runtime CPU FP32",
        "status": "DIAGNÓSTICO",
        "family": "Despliegue / Paridad",
        "chronological_order": "36 (15-17 de Octubre 2026 - Fase 7 / Cierre)",
        "plain_explanation": "Verificación de concordancia numérica muestra a muestra entre la inferencia en PyTorch (GPU con TensorFloat-32) y ONNX Runtime (CPU con FP32 estándar).",
        "key_config": {
            "datos_particion": "RAF-DB Test (3068) y FER-2013 Test (7178) [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Inferencia pareada [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Max diff logits en CPU FP32: 2.58e-5 [A]; Max diff GPU TF32: 0.0102 [A]; Discrepancia en clasificación: exactamente 2 imágenes en RAF-DB test (84.16% vs 84.22%) [A] (backend_flips.json)",
            "test_fer": "Discrepancia en clasificación: exactamente 1 imagen en FER-2013 test (48.57% vs 48.58%) [A]"
        },
        "model": {
            "path": "models/final/best_model_trial21_seed42.pth y .onnx",
            "format": "PTH / ONNX",
            "sha256_short": "2156308f864e / 9d161b3ba13c",
            "sha256": "Ver mapa_modelos.csv",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/test_parity_arithmetic.py y scripts/generate_backend_flips.py",
        "result_location": "results/final/backend_flips.json y backend_table.json",
        "available_artifacts": "results/final/backend_flips.json, backend_table.json",
        "comparability": "Establece la regla metodológica de backend: ONNX CPU FP32 es la cifra titular de la tesis.",
        "discrepancies_and_alerts": "Las 2 muestras discrepantes en RAF-DB test fueron la muestra 1459 (Disgust vs Sad) y la 2802 (Neutral vs Sad).",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E37",
        "name": "Auditoría exhaustiva de archivos ONNX y metadatos de exportación",
        "status": "DIAGNÓSTICO",
        "family": "Despliegue / ONNX",
        "chronological_order": "37 (14 de Octubre 2026 - Fase 5/7)",
        "plain_explanation": "Inspección de grafos computacionales, opsets, versiones de IR, entradas, salidas y hashes SHA256 de todos los archivos ONNX presentes en el repositorio.",
        "key_config": {
            "datos_particion": "Todos los archivos .onnx del repositorio [C]",
            "semilla": "N/A",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Inspección protobuf [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "N/A"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "8 modelos ONNX auditados: todos con opset 14, IR version 7, entrada 'input' [batch_size, 3, 224, 224], salida 'output' [batch_size, 7] [A] (results/final/onnx_models_inventory.json)",
            "test_fer": "N/A"
        },
        "model": {
            "path": "models/final/best_model_trial21_seed42.onnx (y otros 7 modelos ONNX)",
            "format": "ONNX",
            "sha256_short": "Ver onnx_models_inventory.json",
            "sha256": "Ver onnx_models_inventory.json",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/clean_purged_results.py y onnx_models_inventory.json",
        "result_location": "results/final/onnx_models_inventory.json",
        "available_artifacts": "results/final/onnx_models_inventory.json",
        "comparability": "Auditoría de integridad binaria.",
        "discrepancies_and_alerts": "Confirmó la existencia de test_cpu_export.onnx (830752a56b64...) y la duplicación de best_ft_hibrido_v2.onnx en static/models/.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E38",
        "name": "Medición de latencia y throughput en Edge Computing (CPU, GPU host, WebAssembly monohilo)",
        "status": "VIGENTE",
        "family": "Despliegue / Eficiencia",
        "chronological_order": "38 (16-18 de Octubre 2026 - Fase 7)",
        "plain_explanation": "Benchmarking riguroso de latencia con 250 repeticiones y 25 de calentamiento (warmup) sobre CPU host nativa (x86_64), GPU host (RTX 4070) y entorno web monohilo (Node.js WASM).",
        "key_config": {
            "datos_particion": "Lote unitario (batch=1) y lote de 32 [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "250 iteraciones [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Híbrido Final: CPU nativa = 8.68 ms (p95: 10.76 ms, 115.2 FPS) | GPU host = 10.44 ms (p95: 12.71 ms) | Node WASM monohilo = 118.52 ms (p95: 123.91 ms, ~8.4 FPS) [A]; CNN Pura: CPU = 5.30 ms [A]; MobileViT: CPU = 19.21 ms [A]",
            "test_fer": "N/A"
        },
        "model": {
            "path": "models/final/best_model_trial21_seed42.onnx",
            "format": "ONNX",
            "sha256_short": "2156308f864e",
            "sha256": "2156308f864e2d065f4baa7ccfff0cd3d765543a125cd1f4e15beaeddefb6677",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/benchmark_onnx_edge.py y scripts/recheck_edge_latency.py",
        "result_location": "results/final/edge_latency_benchmark.json, edge_latency_recheck.json y results/tables/edge_onnx_benchmark_master.csv",
        "available_artifacts": "results/final/edge_latency_benchmark.json, edge_latency_recheck.json, edge_onnx_benchmark_master.csv",
        "comparability": "Estándar de eficiencia computacional de la tesis.",
        "discrepancies_and_alerts": "ALERTA CONFIRMADA: La cifra '3.86 ms' citada en borradores previos fue declarada formalmente como de ORIGEN NO IDENTIFICADO. La latencia empírica oficial en GPU batch=1 con sincronización estricta CUDA es 10.44 ms. El benchmark de 8.68 ms fue en CPU nativa host, no en WASM navegador.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E39",
        "name": "Paridad de escala de grises del cliente web: aritmética de coma flotante vs redondeo entero Pillow",
        "status": "DIAGNÓSTICO",
        "family": "Despliegue / Paridad",
        "chronological_order": "39 (15 de Octubre 2026 - Fase 7)",
        "plain_explanation": "Análisis y resolución de la discrepancia de tensores producida por la fórmula de escala de grises de coma flotante en JavaScript frente a la implementación entera con desplazamiento de 16 bits de Pillow en C.",
        "key_config": {
            "datos_particion": "300 imágenes de prueba y paquete de paridad de 6 muestras en preprocessing_parity_v2/ [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Test aritmético [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "N/A"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Fórmula flotante (0.299R+0.587G+0.114B)/255 causó un error máximo de tensor de 0.0088 y amplificación de logit de Disgust de 0.3955 en sample_01, produciendo 1 cambio de predicción en 300 muestras (0.33%) [A]. La fórmula entera Pillow ((19595R+38470G+7471B+32768)>>16) logró 100% de paridad exacta (error de tensor = 0) [A]",
            "test_fer": "N/A"
        },
        "model": {
            "path": "models/best_ft_hibrido_v2.onnx y models/final/best_model_trial21_seed42.onnx",
            "format": "ONNX",
            "sha256_short": "cdf7753f516d / 2156308f864e",
            "sha256": "Ver mapa_modelos.csv",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/verify_js_tensor_parity.py y scripts/evaluate_html_grayscale_effect.py",
        "result_location": "results/final/web_grayscale_evaluation.json y discrepancies_reproduction_report.json",
        "available_artifacts": "results/final/web_grayscale_evaluation.json",
        "comparability": "Estudio de paridad entre plataformas.",
        "discrepancies_and_alerts": "La discrepancia fue reproducida exactamente con 0.3955 en logits. Se documentó que el cliente web index.html mantenía la fórmula flotante.",
        "overall_evidence_confidence": "ALTA"
    },
    {
        "id": "E40",
        "name": "Mitigaciones del frontend web y validación en navegador",
        "status": "DIAGNÓSTICO",
        "family": "Despliegue / Web",
        "chronological_order": "40 (15-18 de Octubre 2026 - Fase 7 / Cierre)",
        "plain_explanation": "Evaluación de la implementación de inferencia web en el cliente HTML/JS (templates/index.html) mediante ONNX Runtime Web y pruebas de compatibilidad en Node.js.",
        "key_config": {
            "datos_particion": "Suite de 100 muestras sintéticas y reales en node_compat_100_inputs.json [C]",
            "semilla": "42 [C]",
            "resolucion": "224x224 [C]",
            "epocas_max_ejecutadas": "Test en Node.js [A]",
            "optimizador_lr": "N/A",
            "perdida": "N/A",
            "regularizacion": "N/A",
            "congelamiento": "Inferencia"
        },
        "results": {
            "train": "N/A",
            "val": "N/A",
            "test_raf": "Node.js logró paridad de 100/100 muestras (100.0%) con max diff logits < 1e-4 [A] (node_parity_100_report.json)",
            "test_fer": "N/A"
        },
        "model": {
            "path": "models/final/best_model_trial21_seed42.onnx",
            "format": "ONNX",
            "sha256_short": "2156308f864e",
            "sha256": "2156308f864e2d065f4baa7ccfff0cd3d765543a125cd1f4e15beaeddefb6677",
            "params": 15868275,
            "size_mb": 60.63,
            "certainty": "CONFIRMADO"
        },
        "code_origin": "scripts/test_web_compat_100.js y templates/index.html",
        "result_location": "results/final/node_parity_100_report.json y node_web_compat_report.json",
        "available_artifacts": "results/final/node_parity_100_report.json, templates/index.html",
        "comparability": "Evaluación de compatibilidad web.",
        "discrepancies_and_alerts": "LIMITACIÓN CRÍTICA OBLIGATORIA: La mitigación y el rendimiento en navegador real con webcam NO CUENTAN CON VALIDACIÓN EMPÍRICA EN NAVEGADOR REAL; fue validado exclusivamente en Node.js con tensores estáticos.",
        "overall_evidence_confidence": "ALTA"
    }
]

print(f"Total experimentos estructurados: {len(experimentos)}")

# Guardar registro_experimentos.json
json_out = OUT_DIR / "registro_experimentos.json"
with open(json_out, "w", encoding="utf-8") as f:
    json.dump({
        "metadata": {
            "title": "Registro Unificado de Experimentos FER en Edge Computing",
            "authors": "Sebastián Mendieta y Jean Villavicencio",
            "generated_at": datetime.now().isoformat(),
            "total_experiments": len(experimentos),
            "hierarchy_legend": {
                "[A]": "Archivo crudo primario (JSON, CSV, NPZ, logs, SQLite, modelos)",
                "[N]": "Recalculado por auditoría a partir de [A]",
                "[C]": "Código fuente que generó el resultado",
                "[R]": "Reporte generado por scripts de auditoría",
                "[L]": "Registro de logs del sistema",
                "[T]": "Texto de tesis / borrador de documentación"
            },
            "class_order_confirmed": [
                {"idx": 0, "en": "Angry", "es": "Enojo"},
                {"idx": 1, "en": "Disgust", "es": "Asco"},
                {"idx": 2, "en": "Fear", "es": "Miedo"},
                {"idx": 3, "en": "Happy", "es": "Felicidad"},
                {"idx": 4, "en": "Neutral", "es": "Neutral"},
                {"idx": 5, "en": "Sad", "es": "Tristeza"},
                {"idx": 6, "en": "Surprise", "es": "Sorpresa"}
            ]
        },
        "experiments": experimentos
    }, f, indent=2, ensure_ascii=False)

print("registro_experimentos.json generado exitosamente.")

# Generar EXPERIMENTOS.md completo
md_out = OUT_DIR / "EXPERIMENTOS.md"
with open(md_out, "w", encoding="utf-8") as f:
    f.write("# Registro Integral y Auditoría de Experimentos — Tesis FER en Edge Computing\n\n")
    f.write("**Proyecto de Titulación:** *Reconocimiento de Expresiones Faciales (FER) en Edge Computing para Entrevistas Laborales Automatizadas*\n\n")
    f.write("**Autores:** Sebastián Mendieta y Jean Villavicencio\n\n")
    f.write(f"**Fecha de Auditoría:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
    f.write("**Estado Metodológico:** DOCUMENTO AUDITADO Y VERIFICADO (Fase 1)\n\n")
    f.write("---\n\n")
    
    f.write("## 1. Guía de Lectura y Jerarquía de Procedencia de Evidencia\n\n")
    f.write("Para garantizar máxima honestidad y rigurosidad científica, cada cifra y afirmación técnica en este documento lleva una etiqueta explícita de procedencia:\n\n")
    f.write("| Etiqueta | Nivel de Confianza | Fuente de la Evidencia | Ejemplos |\n")
    f.write("| :---: | :---: | :--- | :--- |\n")
    f.write("| `[A]` | **Máxima** | **Archivo Crudo Primario** | JSON/CSV/NPZ de resultados, logs de ejecución, bases de datos Optuna (`.db`), pesos binarios (`.pth`, `.onnx`). |\n")
    f.write("| `[N]` | **Muy Alta** | **Recalculado por Auditoría** | Métricas recomputadas matemáticamente desde predicciones o logits crudos `[A]`. |\n")
    f.write("| `[C]` | **Alta** | **Código Fuente** | Scripts en `scripts/`, celdas ejecutadas en `notebooks/`. |\n")
    f.write("| `[R]` | **Media** | **Reporte Generado por Script** | `reports/informe_final_consolidado.md`, `reports/fase*.md`. |\n")
    f.write("| `[L]` | **Referencial** | **Registro de Logs de Conversación** | Logs de transcripción del entorno. |\n")
    f.write("| `[T]` | **Referencial** | **Texto de Tesis o Borrador** | Afirmaciones en prosa no respaldadas por archivo crudo. |\n\n")
    f.write("> **Regla de Precedencia:** `[A]` / `[N]` > `[C]` > `[R]` > `[L]` > `[T]`. Toda cifra contradictoria se resolvió a favor del archivo crudo primario, registrando la discrepancia.\n\n")

    f.write("### Verificación Obligatoria del Orden Canónico de las 7 Clases\n\n")
    f.write("Se verificó empíricamente en `results/class_counts.json`, `results/manifest.json` y en los cargadores de datos de PyTorch que el mapeo de clases es estrictamente alfabético de 0 a 6:\n\n")
    f.write("1. **Clase 0:** Enojo / *Angry*\n")
    f.write("2. **Clase 1:** Asco / *Disgust*\n")
    f.write("3. **Clase 2:** Miedo / *Fear*\n")
    f.write("4. **Clase 3:** Felicidad / *Happy*\n")
    f.write("5. **Clase 4:** Neutral / *Neutral*\n")
    f.write("6. **Clase 5:** Tristeza / *Sad*\n")
    f.write("7. **Clase 6:** Sorpresa / *Surprise*\n\n")

    f.write("## 2. Tabla Índice General de Experimentos\n\n")
    f.write("| ID | Nombre Corto | Familia | Estado | Modelo Asociado | Resultado Principal (RAF-DB Test) | Ruta de Evidencia | Confianza |\n")
    f.write("| :---: | :--- | :--- | :---: | :--- | :--- | :--- | :---: |\n")
    for exp in experimentos:
        mod_name = exp["model"]["path"]
        if mod_name.startswith("models/") or mod_name.startswith("notebooks/") or mod_name.startswith("results/"):
            mod_str = f"`{Path(mod_name).name}`"
        else:
            mod_str = mod_name
        res_main = exp["results"].get("test_raf", "N/A")
        if len(res_main) > 55:
            res_main = res_main[:52] + "..."
        f.write(f"| **{exp['id']}** | {exp['name']} | {exp['family']} | `{exp['status']}` | {mod_str} | {res_main} | `{exp['result_location'][:35]}...` | `{exp['overall_evidence_confidence']}` |\n")
    f.write("\n")

    f.write("## 3. Línea de Tiempo: Evolución Histórica del Rendimiento del Modelo\n\n")
    f.write("La siguiente cronología resume los hitos cuantitativos verificados en el conjunto de prueba independiente RAF-DB (N=3068) a lo largo de la tesis:\n\n")
    f.write("```mermaid\ngraph TD\n")
    f.write('  E01["1. Sonda Lineal Inicial (Jul 2026)<br/>RAF Acc: ~58.40%<br/>Extractor Congelado"] --> E12["2. Baseline Híbrido V1 (Jul 2026)<br/>RAF Acc: 61.80% | F1: 0.5460<br/>Sin Positional Encoding"]\n')
    f.write('  E12 --> E14["3. Campeón Histórico V2 (Sep 2026)<br/>RAF Acc: 75.78% | F1: 0.6734<br/>+PosEmbedding + Weighted CE"]\n')
    f.write('  E14 --> E21["4. Ganador Optuna 1 (Sep 2026)<br/>RAF Acc: 67.14% | F1: 0.5891<br/>Class-Balanced Loss preliminar"]\n')
    f.write('  E21 --> E24["5. Estudio Optuna v2 (Oct 2026)<br/>Val F1: 0.7549 (Trial 21)<br/>Búsqueda Bayersiana TPE"]\n')
    f.write('  E24 --> E25["6. Validación Cruzada 5-Folds (Oct 2026)<br/>Val F1: 0.7600 ± 0.0106<br/>Superioridad vs Campeón p=0.0004"]\n')
    f.write('  E25 --> E27["7. Variante Archivada v0 (Oct 2026)<br/>RAF Acc: 82.69% | F1: 0.7408<br/>12 épocas (descartada)"]\n')
    f.write('  E27 --> E28["8. Modelo Final Titular Trial 21 (Oct 2026)<br/>RAF Acc: 84.16% | F1: 0.7631<br/>ONNX CPU FP32 Oficial"]\n')
    f.write('  E28 --> E29["9. Tres Familias Receta Unificada (Oct 2026)<br/>CNN: 85.92% | MobileViT: 84.65% | Híbrido: 84.16%<br/>Análisis de sesgo y latencia edge"]\n')
    f.write("```\n\n")

    f.write("## 4. Mapa de Modelos (Archivo ↔ Experimento)\n\n")
    f.write("| Archivo de Modelo | Formato | Tamaño | SHA256 (12 chars) | Parámetros | Experimento(s) | Certeza |\n")
    f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
    
    # Mapeo manual verificado de archivos
    model_mapping_rows = [
        ("models/final/best_model_trial21_seed42.onnx", "ONNX", "60.63 MB", "2156308f864e", "15,868,275", "E28, E29, E31, E32, E36, E37, E38, E40", "CONFIRMADO (Modelo Titular Oficial)"),
        ("models/final/best_model_trial21_seed42.pth", "PTH", "60.89 MB", "9d161b3ba13c", "15,931,348", "E28, E34, E36", "CONFIRMADO (Checkpoint PyTorch Oficial)"),
        ("models/final/pure_cnn.onnx", "ONNX", "15.31 MB", "baa7ca3a3139", "3,995,507", "E29, E38", "CONFIRMADO (CNN Pura Receta T21)"),
        ("models/final/mobilevit.onnx", "ONNX", "19.13 MB", "da8fabe47608", "4,935,991", "E29, E38", "CONFIRMADO (MobileViT Receta T21)"),
        ("models/best_ft_hibrido_v2.pth", "PTH", "60.91 MB", "fd0d152eee3d", "15,931,348", "E14, E15, E18, E19", "CONFIRMADO (Campeón Histórico PyTorch)"),
        ("models/best_ft_hibrido_v2.onnx", "ONNX", "60.63 MB", "cdf7753f516d", "15,868,275", "E16, E37, E39", "CONFIRMADO (Campeón Histórico ONNX)"),
        ("models/temp_hibrido_v2.pth", "PTH", "60.90 MB", "5f2f80352c5e", "15,931,348", "E10, E13, E20, E24", "CONFIRMADO (Etapa A Congelado)"),
        ("models/best_ft_hibrido_v2_optuna.pth", "PTH", "60.91 MB", "e7c30fe7107b", "15,931,348", "E21, E18", "CONFIRMADO (Optuna 1 Trial 2 Reentrenado)"),
        ("models/cv/trial_21_fold{0..4}_best.pth", "PTH (x5)", "60.89 MB c/u", "4afcd08513b1...", "15,931,348", "E25, E26", "CONFIRMADO (Folds CV Trial 21)"),
        ("models/cv/campeon_fold{0..4}_best.pth", "PTH (x5)", "60.89 MB c/u", "28dc7c6c79f9...", "15,931,348", "E25, E26", "CONFIRMADO (Folds CV Campeón)"),
        ("models/cv/trial_16_fold{0..4}_best.pth", "PTH (x5)", "60.89 MB c/u", "a0a6856cd083...", "15,931,348", "E25, E26", "CONFIRMADO (Folds CV Trial 16)"),
        ("models/cv_init/fold{0..4}.pth", "PTH (x5)", "60.86 MB c/u", "3b06d97946f2...", "15,931,348", "E25", "CONFIRMADO (Pesos Iniciales CV)"),
        ("models/face_landmarker.task", "TASK", "3.58 MB", "64184e229b26", "MediaPipe 478 pts", "E35", "CONFIRMADO (Extracción Landmarks)"),
        ("results/final/archive_v0_variant/best_model_trial21_seed42.onnx", "ONNX", "60.63 MB", "bf87638ceaf5", "15,868,275", "E27", "CONFIRMADO (Variante v0 archivada)"),
        ("results/final/archive_v0_variant/best_model_trial21_seed42.pth", "PTH", "60.91 MB", "83571bfb7f9a", "15,931,348", "E27", "CONFIRMADO (Variante v0 archivada)"),
        ("models/best_hybrid_model.pth", "PTH", "65.61 MB", "ce32075d206c", "21,199,241", "E01, E12", "CONFIRMADO (Híbrido V1 Histórico)"),
        ("notebooks/hybrid_finetuned.pth", "PTH", "65.61 MB", "bafd496547b7", "21,199,241", "E09", "CONFIRMADO (Híbrido Prototipo 256d)"),
        ("models/fer_model_final.onnx", "ONNX", "60.40 MB", "c741e52506b5", "15,805,555", "E37", "CONFIRMADO (Exportación temprana Julio 2026)"),
        ("models/final/test_cpu_export.onnx", "ONNX", "60.62 MB", "830752a56b64", "15,868,275", "E37", "CONFIRMADO (Exportación de prueba CPU)")
    ]
    for row in model_mapping_rows:
        f.write(f"| `{row[0]}` | {row[1]} | {row[2]} | `{row[3]}` | {row[4]} | {row[5]} | {row[6]} |\n")
    f.write("\n")

    f.write("## 5. Mapa de Notebooks del Repositorio\n\n")
    f.write("| Notebook | Experimentos que Contiene | Celdas Clave de Métricas | Valores Verificados en Salidas |\n")
    f.write("| :--- | :--- | :--- | :--- |\n")
    f.write("| `notebooks/fase2_modelado_evaluacion.ipynb` | E01, E02, E12 | Celdas 19, 20, 26, 29, 32 | RAF Test Acc = 61.80%, FER Test Acc = 36.29% |\n")
    f.write("| `notebooks/fase2_modelado_evaluacion_v2.ipynb` | E03, E04, E05, E06, E10, E11, E13, E14, E15, E16 | Celdas 6, 8, 10, 12, 14, 16, 17, 19, 20, 22 | Val Acc E10 = 76.24%, Val Acc E14 = 76.24%, Test RAF E16 = 75.78%, Test FER = 42.35% |\n")
    f.write("| `optuna_search_fase_b.ipynb` | E20, E21 | Celdas 4, 8, 12 | 25 ensayos multiobjetivo, selección de Trial 2 |\n")
    f.write("| `notebooks/04_deep_fine_tuning_y_analisis.ipynb` | E09 | Celdas 12-18 | Prototipo híbrido temprano d=256 |\n")
    f.write("| `notebooks/fase2_notebook_definitivo.ipynb` | E28, E29, E31 | Celdas 4, 6 | Resumen consolidado y oclusión |\n")
    f.write("| `fase2_notebook_final_consolidado.ipynb` | E28, E29 | Celdas 2, 4 | Métricas consolidadas preliminares |\n\n")

    f.write("## 6. Sección de Discrepancias Resueltas y Alertas de Integridad\n\n")
    f.write("A continuación se detallan las 9 alertas metodológicas identificadas en la auditoría:\n\n")
    f.write("### 1. Vector de Conteos de Clase Escrito a Mano en el Campeón V2 (E13, E14)\n")
    f.write("- **Evidencia:** En `notebooks/fase2_modelado_evaluacion_v2.ipynb` (Celda 16, línea 35) se escribió literalmente `counts = [5741, 230, 831, 3816, 2244, 577, 1007]` (suma 14,446).\n")
    f.write("- **Realidad Cruda:** El particionamiento 80% real contenía `[558, 576, 224, 3866, 2010, 1579, 1004]` (suma 9,817). Esto provocó que el Campeón V2 recibiera un peso artificialmente elevado en Asco (3.32) y reducido en Enojo (0.13).\n")
    f.write("- **Resolución:** Documentado formalmente en `results/optuna_v2/baseline_weights_audit.json`. En Optuna v2 y en la validación cruzada se corrigió usando los conteos reales del split.\n\n")

    f.write("### 2. Existencia de Múltiples Archivos ONNX con Nombres Similares\n")
    f.write("- **Evidencia:** Se identificaron 8 variantes ONNX en el disco.\n")
    f.write("- **Resolución:** El **único modelo titular oficial** es `models/final/best_model_trial21_seed42.onnx` con SHA256 `2156308f864e...` y 63,580,262 bytes. La variante archivada v0 `results/final/archive_v0_variant/best_model_trial21_seed42.onnx` posee SHA256 `bf87638ceaf5...` (63,580,272 bytes) y corresponde a la corrida preliminar de 12 épocas.\n\n")

    f.write("### 3. Cifra de Latencia en GPU '3.86 ms' Clasificada como de Origen No Identificado\n")
    f.write("- **Evidencia:** En borradores previos se citaba '3.86 ms' de latencia en GPU.\n")
    f.write("- **Resolución:** Tras auditar todos los logs y scripts de benchmarking, se determinó en `results/final/discrepancies_reproduction_report.json` que la cifra no figura en ningún log reproducible. La latencia empírica oficial en GPU batch=1 con sincronización CUDA es **10.44 ms** (p95: 12.71 ms). La cifra de 8.68 ms corresponde a inferencia en CPU host x86_64.\n\n")

    f.write("### 4. Cifras Espurias Purgadas en Reportes Preliminares\n")
    f.write("- Se detectó una cita espuria de MobileViT con exactitud '79.99% / 44.97%'; la evidencia cruda demostró que correspondía a la exactitud de validación del Trial 19 de Optuna.\n")
    f.write("- Se detectó la mención de un 'Híbrido ResNet+Transformer con 11.2M parámetros'; el modelo real de la tesis es EfficientNet-B0 + Transformer con **15,868,275 parámetros** en ONNX.\n\n")

    f.write("### 5. Error Aritmético en Tasas de Confusión de Neutral en FER-2013\n")
    f.write("- En borradores previos figuraban tasas de confusión Neutral->Disgust en FER de 7.50%, 10.44% y 9.12%. Se descubrió en `results/final/confusion_matrices_three_families.json` que el script previo dividió erróneamente las cuentas de FER por el soporte de RAF-DB (N=680) en vez del soporte de FER (N=1233). Las tasas reales y corregidas son: Híbrido: **4.14%** (51/1233), CNN pura: **5.11%** (63/1233), MobileViT: **4.70%** (58/1233).\n\n")

    f.write("### 6. Paridad Aritmética de Escala de Grises en JavaScript (Web)\n")
    f.write("- La fórmula de coma flotante en `templates/index.html` `(0.299*R + 0.587*G + 0.114*B)/255.0` causaba un error de tensor de hasta 0.0088 y amplificaba el logit de Disgust en 0.3955. La paridad entera de 16 bits de Pillow elimina la discrepancia a cero.\n\n")

    f.write("### 7. Validación Web en Navegador Real: Declaración de Limitación\n")
    f.write("- La suite de paridad web fue ejecutada exitosamente sobre Node.js (100/100 muestras exactas en `node_parity_100_report.json`), pero **NO CUENTA CON VALIDACIÓN EMPÍRICA EN NAVEGADOR REAL CON STREAM DE WEBCAM**. Se declara explícitamente como limitación técnica abierta.\n\n")

    f.write("## 7. Fichas Detalladas de los 40 Experimentos\n\n")

    for exp in experimentos:
        f.write(f"### [{exp['id']}] {exp['name']}\n\n")
        f.write(f"- **Estado:** `{exp['status']}`\n")
        f.write(f"- **Familia:** {exp['family']}\n")
        f.write(f"- **Orden cronológico:** {exp['chronological_order']}\n")
        f.write(f"- **Explicación sencilla (para no expertos):** {exp['plain_explanation']}\n\n")
        
        f.write("**Configuración clave:**\n\n")
        f.write("| Parámetro | Valor Verificado |\n")
        f.write("| :--- | :--- |\n")
        for k, v in exp["key_config"].items():
            f.write(f"| {k.replace('_', ' ').capitalize()} | {v} |\n")
        f.write("\n")

        f.write("**Qué se obtuvo:**\n")
        f.write(f"- **Entrenamiento (Train):** {exp['results'].get('train', 'NO DISPONIBLE')}\n")
        f.write(f"- **Validación (Val):** {exp['results'].get('val', 'NO DISPONIBLE')}\n")
        f.write(f"- **Prueba RAF-DB (Test In-Domain):** {exp['results'].get('test_raf', 'NO DISPONIBLE')}\n")
        f.write(f"- **Prueba FER-2013 (Test Cross-Domain):** {exp['results'].get('test_fer', 'NO DISPONIBLE')}\n\n")

        f.write("**Modelo de este experimento:**\n")
        mod = exp["model"]
        f.write(f"- **Ruta:** `{mod['path']}`\n")
        f.write(f"- **Formato:** {mod['format']} | **Tamaño:** {mod['size_mb']} MB | **Parámetros:** {mod['params']}\n")
        f.write(f"- **SHA256 (12 caracteres):** `{mod['sha256_short']}`\n")
        f.write(f"- **Certeza de Atribución:** `{mod['certainty']}`\n\n")

        f.write(f"- **Código que lo ejecutó:** `{exp['code_origin']}`\n")
        f.write(f"- **Dónde está el resultado:** `{exp['result_location']}`\n")
        f.write(f"- **Artefactos disponibles para el notebook:** {exp['available_artifacts']}\n")
        f.write(f"- **Comparabilidad:** {exp['comparability']}\n")
        f.write(f"- **Discrepancias y alertas:** {exp['discrepancies_and_alerts']}\n")
        f.write(f"- **Confianza global de la evidencia:** `{exp['overall_evidence_confidence']}`\n\n")
        f.write("---\n\n")

    f.write("## 8. Lista de Ítems NO DISPONIBLES y Búsquedas Realizadas\n\n")
    f.write("Para cumplir con la Regla de Oro 3 (no estimar ni inventar datos), se lista formalmente qué métricas no existen en ningún archivo del proyecto y las rutas exactas donde fueron buscadas:\n\n")
    f.write("1. **Checkpoints binarios de E02 y E03 (Resolución 96x96):** Fueron evaluados en celdas interactivas en memoria y sus pesos se sobrescribieron. Búsqueda en: `models/`, `backup/` -> No encontrados (`MODELO NO CONSERVADO`).\n")
    f.write("2. **Métricas en FER-2013 de E01 a E11:** En las fases iniciales de la tesis solo se evaluaba sobre RAF-DB. Búsqueda en: `results/fase1/`, `results/metrics/` -> No se realizaron evaluaciones cross-domain tempranas.\n")
    f.write("3. **Pesos individuales de los 25 ensayos de Optuna 1 (E20):** Solo se almacenaron las métricas escalares y los hiperparámetros en `optuna_fase_b.db`. Búsqueda en: `models/` -> Solo se conservó el reentrenamiento del Trial 2 (`best_ft_hibrido_v2_optuna.pth`).\n")
    f.write("4. **Latencia empírica en navegador web real con webcam:** Solo se dispone de la medición en Node.js monohilo WASM (`results/tables/edge_onnx_benchmark_master.csv`). Búsqueda en: logs y reportes -> `NO VERIFICADO EN NAVEGADOR`.\n\n")

    f.write("## 9. Registro de Revisiones y Cambios Posteriores\n\n")
    f.write(f"- **Versión 1.0.0 ({datetime.now().strftime('%Y-%m-%d %H:%M')}):** Versión inicial completa y congelada antes de la construcción del notebook.\n")

print("EXPERIMENTOS.md generado exitosamente.")

# Congelar versión v1
frozen_out = OUT_DIR / "EXPERIMENTOS_v1_congelado.md"
shutil.copyfile(md_out, frozen_out)
print(f"Versión congelada creada en {frozen_out.name}")

# Actualizar mapa_modelos.csv con los IDs de experimentos mapeados
mapa_csv_out = OUT_DIR / "mapa_modelos.csv"
if mapa_csv_out.exists():
    rows = []
    with open(mapa_csv_out, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if "experimento_id" not in fieldnames:
            fieldnames = list(fieldnames) + ["experimento_id", "certeza"]
        for r in reader:
            p = r["path"]
            # Buscar coincidencia en model_mapping_rows
            matched_exp = "N/A"
            matched_certeza = "AMBIGUO"
            for m_path, _, _, m_sha, _, exp_ids, cert in model_mapping_rows:
                if p == m_path or r["sha256_short"] == m_sha or m_path.endswith(Path(p).name):
                    matched_exp = exp_ids
                    matched_certeza = cert.split()[0]
                    break
            r["experimento_id"] = matched_exp
            r["certeza"] = matched_certeza
            rows.append(r)
            
    with open(mapa_csv_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("mapa_modelos.csv actualizado con IDs de experimentos y certeza.")

print("Fase 1 completada con éxito rotundo.")
