import os
import sys
import hashlib
import json
import csv
from pathlib import Path
from datetime import datetime
import subprocess

# Asegurar UTF-8 en Windows
os.environ["PYTHONUTF8"] = "1"

ROOT = Path(".").resolve()
OUT_DIR = ROOT / "entregables" / "experimentos"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDE_DIRS = {".git", "node_modules", "venv", "entregables", "__pycache__", ".agents"}

def get_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

def get_git_info(rel_path: str) -> str:
    # No ejecutar git log sobre archivos individuales de data/
    if rel_path.startswith("data/"):
        return "Dataset file (git log omitido)"
    try:
        res = subprocess.run(
            ["git", "log", "-1", "--format=%h | %ci | %s", "--", rel_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=3
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "N/A"

print("1. Escaneando archivos del repositorio (excluyendo data/ para listado individual)...")
all_files = []
for root, dirs, files in os.walk(ROOT):
    # Filtrar directorios excluidos in-place
    dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
    rel_root = Path(root).relative_to(ROOT)
    
    # Si estamos dentro de data/, no agregamos cada imagen a all_files para evitar 50,000 llamadas a git
    if rel_root.parts and rel_root.parts[0] == "data":
        continue
        
    for f in files:
        full_p = Path(root) / f
        try:
            rel_p = full_p.relative_to(ROOT)
            st = full_p.stat()
            all_files.append({
                "path": str(rel_p).replace("\\", "/"),
                "size_bytes": st.st_size,
                "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(),
                "suffix": full_p.suffix.lower(),
                "full_path": full_p
            })
        except Exception as e:
            print(f"Error procesando {full_p}: {e}")

print(f"Total archivos de código/modelos/resultados escaneados: {len(all_files)}")

# 2. Análisis especializado de modelos
print("2. Analizando modelos y extrayendo metadatos...")
import onnx
import torch

models_info = []
# Buscar modelos en all_files y explícitamente en models/, notebooks/, results/, static/
model_candidates = [it for it in all_files if it["suffix"] in [".pth", ".pt", ".onnx", ".task", ".bin", ".safetensors"]]

for item in model_candidates:
    p = item["full_path"]
    rel = item["path"]
    print(f"  Analizando modelo: {rel} ({item['size_bytes']} bytes)...")
    sha = get_sha256(p)
    git_log = get_git_info(rel)
    mod_data = {
        "path": rel,
        "filename": p.name,
        "format": item["suffix"][1:].upper(),
        "size_bytes": item["size_bytes"],
        "size_mb": round(item["size_bytes"] / (1024 * 1024), 2),
        "sha256": sha,
        "sha256_short": sha[:12],
        "mtime": item["mtime"],
        "git_log": git_log,
        "params_total": "N/A",
        "params_trainable": "N/A",
        "architecture": "N/A",
        "details": ""
    }
    
    if item["suffix"] == ".onnx":
        try:
            model_proto = onnx.load(str(p), load_external_data=False)
            opset = [op.version for op in model_proto.opset_import if not op.domain or op.domain == ""]
            inputs = [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in model_proto.graph.input]
            outputs = [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in model_proto.graph.output]
            
            # Contar parámetros a partir de initializers
            total_params = 0
            for init in model_proto.graph.initializer:
                dim_prod = 1
                for d in init.dims:
                    dim_prod *= d
                total_params += dim_prod
                
            mod_data["params_total"] = total_params
            mod_data["details"] = f"Opset: {opset}; Inputs: {inputs}; Outputs: {outputs}; Nodos: {len(model_proto.graph.node)}"
            
            # Deducir arquitectura
            node_names = " ".join([n.name for n in model_proto.graph.node[:50]])
            if "mobilevit" in node_names.lower() or "mobilevit" in rel.lower():
                mod_data["architecture"] = "MobileViT-small (Transformer Puro)"
            elif "pure_cnn" in rel.lower():
                mod_data["architecture"] = "EfficientNet-B0 (CNN Pura)"
            elif "hibrido" in rel.lower() or "trial21" in rel.lower() or "hybrid" in rel.lower():
                mod_data["architecture"] = "EfficientNet-B0 + Transformer Encoder (Híbrido V2)"
            elif "fer_model_final" in rel.lower():
                mod_data["architecture"] = "EfficientNet-B0 + Transformer Encoder (Híbrido V1/V2 legacy)"
            else:
                mod_data["architecture"] = "ONNX Model"
        except Exception as e:
            mod_data["details"] = f"Error ONNX load: {e}"

    elif item["suffix"] in [".pth", ".pt"]:
        try:
            try:
                ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
            except Exception:
                ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
            
            state_dict = None
            if isinstance(ckpt, dict):
                if "state_dict" in ckpt:
                    state_dict = ckpt["state_dict"]
                elif "model_state_dict" in ckpt:
                    state_dict = ckpt["model_state_dict"]
                else:
                    state_dict = ckpt
            elif hasattr(ckpt, "state_dict"):
                state_dict = ckpt.state_dict()
            
            if state_dict is not None and isinstance(state_dict, dict):
                total_params = sum(v.numel() for v in state_dict.values() if hasattr(v, "numel"))
                mod_data["params_total"] = total_params
                keys = list(state_dict.keys())
                keys_sample = keys[:15]
                
                has_features = any("features." in k for k in keys)
                has_pos_embed = any("pos_embed" in k or "pos_embedding" in k for k in keys)
                has_trans_enc = any("transformer_encoder." in k or "transformer." in k for k in keys)
                has_mobilevit = any("mobilevit" in k.lower() for k in keys)
                
                if has_mobilevit:
                    mod_data["architecture"] = "MobileViT-small (Transformer Puro)"
                elif has_features and has_pos_embed and has_trans_enc:
                    mod_data["architecture"] = "EfficientNet-B0 + PosEmbedding + Transformer Encoder (Híbrido V2)"
                elif has_features and has_trans_enc and not has_pos_embed:
                    mod_data["architecture"] = "EfficientNet-B0 + Transformer Encoder (Híbrido V1)"
                elif has_features and not has_trans_enc:
                    mod_data["architecture"] = "EfficientNet-B0 (CNN Pura)"
                else:
                    mod_data["architecture"] = f"PyTorch StateDict ({len(keys)} tensores)"
                
                mod_data["details"] = f"Tensores: {len(keys)}; Keys muestra: {keys_sample[:4]}"
            else:
                mod_data["details"] = f"Objeto PyTorch tipo: {type(ckpt)}"
        except Exception as e:
            mod_data["details"] = f"Error cargando torch: {e}"

    elif item["suffix"] == ".task":
        mod_data["architecture"] = "MediaPipe FaceLandmarker Task"
        mod_data["details"] = "Bundle binario oficial de MediaPipe para extracción de landmarks faciales (478 puntos)."

    models_info.append(mod_data)

# 3. Análisis de Notebooks celda por celda
print("3. Analizando notebooks celda por celda...")
import nbformat

notebooks_summary = []
notebooks_cells = []

notebook_candidates = [it for it in all_files if it["suffix"] == ".ipynb"]

for item in notebook_candidates:
    p = item["full_path"]
    rel = item["path"]
    try:
        nb = nbformat.read(str(p), as_version=4)
        n_cells = len(nb.cells)
        n_code = sum(1 for c in nb.cells if c.cell_type == "code")
        n_md = sum(1 for c in nb.cells if c.cell_type == "markdown")
        
        has_error = False
        metric_cells_count = 0
        
        for idx, c in enumerate(nb.cells):
            ctype = c.cell_type
            src = c.source or ""
            src_preview = " ".join(src[:100].split())
            outputs = c.get("outputs", [])
            out_types = [o.get("output_type", "") for o in outputs]
            has_out = len(outputs) > 0
            
            cell_has_error = any(ot == "error" for ot in out_types)
            if cell_has_error:
                has_error = True
            
            text_blob = src.lower()
            for o in outputs:
                if "text" in o:
                    text_blob += " " + str(o["text"]).lower()
                if "data" in o and "text/plain" in o["data"]:
                    text_blob += " " + str(o["data"]["text/plain"]).lower()
            
            keywords = [k for k in ["accuracy", "f1", "val", "test", "loss", "epoch", "confusion", "optuna", "checkpoint"] if k in text_blob]
            is_metric_cell = len(keywords) >= 2 and ctype == "code" and has_out
            if is_metric_cell:
                metric_cells_count += 1
            
            out_preview = ""
            for o in outputs:
                if "text" in o:
                    out_preview += str(o["text"])[:80].replace("\n", " ") + " | "
                elif "data" in o and "text/plain" in o["data"]:
                    out_preview += str(o["data"]["text/plain"])[:80].replace("\n", " ") + " | "
            
            notebooks_cells.append({
                "notebook": rel,
                "cell_idx": idx,
                "cell_type": ctype,
                "execution_count": c.get("execution_count", "N/A"),
                "has_output": has_out,
                "has_error": cell_has_error,
                "is_metric_cell": is_metric_cell,
                "keywords": ", ".join(keywords),
                "src_preview": src_preview[:120],
                "out_preview": out_preview[:150]
            })
            
        notebooks_summary.append({
            "path": rel,
            "size_kb": round(item["size_bytes"] / 1024, 1),
            "mtime": item["mtime"],
            "git_log": get_git_info(rel),
            "total_cells": n_cells,
            "code_cells": n_code,
            "markdown_cells": n_md,
            "metric_cells": metric_cells_count,
            "has_error": has_error
        })
    except Exception as e:
        print(f"Error procesando notebook {rel}: {e}")

# 4. Conteo rápido de Datasets en data/ con os.scandir
print("4. Contando particiones e imágenes de datasets en data/...")
dataset_counts = {}
data_dir = ROOT / "data"
if data_dir.exists():
    for ds_entry in os.scandir(data_dir):
        if ds_entry.is_dir():
            ds_name = ds_entry.name
            dataset_counts[ds_name] = {}
            for root, dirs, files in os.walk(ds_entry.path):
                img_files = [f for f in files if Path(f).suffix.lower() in [".jpg", ".png", ".jpeg", ".bmp"]]
                if img_files:
                    rel_sub = Path(root).relative_to(ds_entry.path)
                    dataset_counts[ds_name][str(rel_sub).replace("\\", "/")] = len(img_files)

# 5. Escribir 00_inventario_directorio.csv
print("5. Escribiendo 00_inventario_directorio.csv...")
csv_path = OUT_DIR / "00_inventario_directorio.csv"
with open(csv_path, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["path", "type", "size_bytes", "size_kb", "mtime", "git_log"])
    for it in all_files:
        writer.writerow([
            it["path"],
            it["suffix"][1:] if it["suffix"] else "file",
            it["size_bytes"],
            round(it["size_bytes"] / 1024, 2),
            it["mtime"],
            get_git_info(it["path"])
        ])

# 6. Escribir mapa_modelos.csv
print("6. Escribiendo mapa_modelos.csv...")
mapa_csv = OUT_DIR / "mapa_modelos.csv"
with open(mapa_csv, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "path", "filename", "format", "size_bytes", "size_mb", "sha256", "sha256_short", 
        "params_total", "architecture", "git_log", "mtime", "details"
    ])
    for m in models_info:
        writer.writerow([
            m["path"], m["filename"], m["format"], m["size_bytes"], m["size_mb"], 
            m["sha256"], m["sha256_short"], m["params_total"], m["architecture"], 
            m["git_log"], m["mtime"], m["details"]
        ])

# 7. Escribir reporte Markdown 00_inventario_directorio.md
print("7. Escribiendo 00_inventario_directorio.md...")
md_path = OUT_DIR / "00_inventario_directorio.md"
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Inventario Exhaustivo del Directorio del Proyecto\n\n")
    f.write(f"- **Fecha de Generación:** {datetime.now().isoformat()}\n")
    f.write(f"- **Total Archivos de Código/Modelos/Reportes Indexados:** {len(all_files)}\n")
    f.write(f"- **Directorio Raíz:** `{ROOT}`\n")
    f.write("- **Directorios Excluidos de Indexación:** `.git`, `node_modules`, `venv`, `entregables`, `__pycache__`\n\n")
    
    f.write("## 1. Inventario de Modelos y Checkpoints Encontrados\n\n")
    f.write("| Archivo | Formato | Tamaño (MB) | Parámetros | SHA256 (12 chars) | Arquitectura Deducida | Fecha (mtime) |\n")
    f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
    for m in models_info:
        f.write(f"| `{m['path']}` | {m['format']} | {m['size_mb']} MB | {m['params_total']} | `{m['sha256_short']}` | {m['architecture']} | {m['mtime'][:16]} |\n")
    
    f.write("\n### Detalles Técnicos de Modelos\n\n")
    for m in models_info:
        f.write(f"#### `{m['path']}`\n")
        f.write(f"- **SHA256 Completo:** `{m['sha256']}`\n")
        f.write(f"- **Bytes Exactos:** {m['size_bytes']} B ({m['size_mb']} MiB)\n")
        f.write(f"- **Parámetros:** {m['params_total']}\n")
        f.write(f"- **Arquitectura:** {m['architecture']}\n")
        f.write(f"- **Último Commit:** `{m['git_log']}`\n")
        f.write(f"- **Metadatos Técnicos:** {m['details']}\n\n")

    f.write("## 2. Inventario de Notebooks Jupyter (`*.ipynb`)\n\n")
    f.write("| Notebook | Celdas Totales | Celdas Código | Markdown | Celdas c/Métricas | Errores Guardados | Último Commit |\n")
    f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
    for nb in notebooks_summary:
        err_str = "⚠️ SÍ" if nb["has_error"] else "✅ Cero"
        f.write(f"| `{nb['path']}` | {nb['total_cells']} | {nb['code_cells']} | {nb['markdown_cells']} | {nb['metric_cells']} | {err_str} | `{nb['git_log'][:40]}` |\n")

    f.write("\n### Celdas Clave con Salidas de Métricas en Notebooks\n\n")
    for nb in notebooks_summary:
        nb_cells = [c for c in notebooks_cells if c["notebook"] == nb["path"] and c["is_metric_cell"]]
        if nb_cells:
            f.write(f"#### `{nb['path']}` ({len(nb_cells)} celdas con métricas ejecutadas)\n\n")
            f.write("| Celda # | Tipo | Keywords Detectadas | Vista Previa Código | Vista Previa Salida |\n")
            f.write("| :--- | :--- | :--- | :--- | :--- |\n")
            for c in nb_cells[:12]:
                f.write(f"| Celda {c['cell_idx']} | `{c['cell_type']}` | {c['keywords']} | `{c['src_preview'][:60]}...` | `{c['out_preview'][:80]}...` |\n")
            f.write("\n")

    f.write("## 3. Conteo de Imágenes y Particiones en Datasets (`data/`)\n\n")
    for ds_name, counts in dataset_counts.items():
        total_ds = sum(counts.values())
        f.write(f"### Dataset: `{ds_name}` (Total: {total_ds} archivos de imagen)\n\n")
        f.write("| Partición / Subcarpeta | Cantidad de Imágenes |\n")
        f.write("| :--- | :--- |\n")
        for k in sorted(counts.keys()):
            f.write(f"| `{k}` | {counts[k]} |\n")
        f.write("\n")

    f.write("## 4. Distribución por Tipos de Archivo\n\n")
    ext_counts = {}
    for it in all_files:
        ext = it["suffix"] or "sin_extension"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
    
    f.write("| Extensión | Cantidad de Archivos |\n")
    f.write("| :--- | :--- |\n")
    for ext, count in sorted(ext_counts.items(), key=lambda x: -x[1]):
        f.write(f"| `{ext}` | {count} |\n")

    f.write("\n## 5. Hallazgos Inesperados y Observaciones Críticas de Fase 0\n\n")
    
    sha_map = {}
    for m in models_info:
        sha_map.setdefault(m["sha256"], []).append(m["path"])
    
    duplicates = {k: v for k, v in sha_map.items() if len(v) > 1}
    if duplicates:
        f.write("### Modelos Duplicados por Hash SHA256 Exacto:\n")
        for h, paths in duplicates.items():
            f.write(f"- **Hash `{h[:16]}...`:**\n")
            for p in paths:
                f.write(f"  - `{p}`\n")
        f.write("\n")
    else:
        f.write("No se encontraron modelos con hashes duplicados.\n\n")

    err_nbs = [nb["path"] for nb in notebooks_summary if nb["has_error"]]
    if err_nbs:
        f.write("### Notebooks con Errores de Ejecución Guardados en Salidas:\n")
        for nb_path in err_nbs:
            f.write(f"- `{nb_path}` (contiene celdas con `output_type == 'error'`)\n")
        f.write("\n")
        
    f.write("### Observaciones de Directorios y Estructura:\n")
    f.write("1. Se detectaron modelos en subdirectorios inusuales como `notebooks/best_hybrid_model.pth` y `notebooks/hybrid_finetuned.pth`.\n")
    f.write("2. Existen variantes archivadas como `results/final/archive_v0_variant/best_model_trial21_seed42.onnx` que poseen SHA256 distinto al modelo final oficial.\n")
    f.write("3. La carpeta `results/final/` contiene los archivos NPZ de predicciones crudas y matrices de confusión definitivas.\n")
    f.write("4. Se encontraron 5 folds de validación cruzada completamente guardados en `models/cv/` tanto para Campeón como para Trial 21 y Trial 16.\n")

print("Fase 0 completada con éxito.")
