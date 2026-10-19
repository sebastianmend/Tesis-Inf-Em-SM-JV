"""
scripts/audit_q3_bytes.py

Auditoría para Q3.b:
Calcula con os.stat los tamaños exactos en bytes de los modelos finales y su equivalencia
exacta en MiB (base binaria 1024^2) y MB (base decimal 10^6).
"""

import sys
import os
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = Path(__file__).resolve().parent.parent

PTH_PATH = REPO_ROOT / 'models/final/best_model_trial21_seed42.pth'
ONNX_PATH = REPO_ROOT / 'models/final/best_model_trial21_seed42.onnx'

def main():
    print("=== AUDITORÍA Q3.b: TAMAÑOS EXACTOS EN BYTES CON os.stat ===")
    if PTH_PATH.exists():
        st_pth = os.stat(PTH_PATH)
        bytes_pth = st_pth.st_size
        mib_pth = bytes_pth / (1024 * 1024)
        mb_pth = bytes_pth / 1_000_000
        print(f"Archivo PyTorch: {PTH_PATH.relative_to(REPO_ROOT).as_posix()}")
        print(f"  st_size (bytes): {bytes_pth}")
        print(f"  Tamaño en MiB (bytes / 1024^2): {mib_pth:.15f} MiB")
        print(f"  Tamaño en MB decimal (bytes / 10^6): {mb_pth:.6f} MB")
    else:
        print(f"[NO EXISTE: {PTH_PATH}]")

    print()
    if ONNX_PATH.exists():
        st_onnx = os.stat(ONNX_PATH)
        bytes_onnx = st_onnx.st_size
        mib_onnx = bytes_onnx / (1024 * 1024)
        mb_onnx = bytes_onnx / 1_000_000
        print(f"Archivo ONNX: {ONNX_PATH.relative_to(REPO_ROOT).as_posix()}")
        print(f"  st_size (bytes): {bytes_onnx}")
        print(f"  Tamaño en MiB (bytes / 1024^2): {mib_onnx:.15f} MiB")
        print(f"  Tamaño en MB decimal (bytes / 10^6): {mb_onnx:.6f} MB")
    else:
        print(f"[NO EXISTE: {ONNX_PATH}]")

if __name__ == '__main__':
    main()
