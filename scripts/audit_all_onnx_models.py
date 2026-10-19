"""
scripts/audit_all_onnx_models.py

Genera un inventario formal y riguroso de todos los modelos .onnx presentes en el repositorio:
- Ruta relativa
- Tamaño en bytes
- Hash SHA-256
- Número de parámetros (calculado a partir de los inicializadores del grafo ONNX)
- Opset version e IR version
Salida guardada en 'results/final/onnx_models_inventory.json'.
"""

import hashlib
import json
from pathlib import Path
import onnx

repo_root = Path(__file__).resolve().parent.parent

def count_onnx_params(onnx_path):
    try:
        model = onnx.load(str(onnx_path), load_external_data=False)
        total_params = 0
        for init in model.graph.initializer:
            # Producto de dimensiones del tensor inicializador
            dims = list(init.dims)
            if len(dims) == 0:
                p_count = 1
            else:
                p_count = 1
                for d in dims:
                    p_count *= d
            total_params += p_count
        return total_params, model.opset_import[0].version, model.ir_version
    except Exception as e:
        return f"ERROR: {e}", None, None

def get_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== INVENTARIO DE MODELOS ONNX EN EL REPOSITORIO ===")
    onnx_files = sorted(repo_root.glob('**/*.onnx'))
    # Filtrar node_modules y venv
    clean_onnx_files = [
        f for f in onnx_files 
        if 'node_modules' not in f.parts and 'venv' not in f.parts and '.git' not in f.parts
    ]

    inventory = []
    for f in clean_onnx_files:
        rel_path = f.relative_to(repo_root).as_posix()
        size_bytes = f.stat().st_size
        sha = get_sha256(f)
        params, opset, ir_ver = count_onnx_params(f)
        inventory.append({
            'relative_path': rel_path,
            'size_bytes': size_bytes,
            'size_mb': round(size_bytes / (1024**2), 2),
            'sha256': sha,
            'parameters': params,
            'opset_version': opset,
            'ir_version': ir_ver
        })
        print(f"{rel_path}: {size_bytes} bytes | Params: {params} | Opset: {opset} | SHA256: {sha[:16]}...")

    out_file = repo_root / 'results/final/onnx_models_inventory.json'
    with open(out_file, 'w', encoding='utf-8') as out_f:
        json.dump(inventory, out_f, indent=2)
    print(f"\nInventario guardado en: {out_file}")

if __name__ == '__main__':
    main()
