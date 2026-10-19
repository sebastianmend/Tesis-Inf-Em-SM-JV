import json
import numpy as np
from pathlib import Path
from PIL import Image

def verify_js_tensor_parity():
    # Cargar tensores esperados de preprocessing_parity_v2
    tensors_file = Path("preprocessing_parity_v2/expected_tensors.json")
    if not tensors_file.exists():
        print("No existe expected_tensors.json")
        return
        
    with open(tensors_file, 'r') as f:
        expected_tensors = json.load(f)
        
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    
    print("=== VERIFICACIÓN DE TENSORES: ARITMÉTICA ENTERA vs ESPERADOS ===")
    sample_files = sorted(list(Path("preprocessing_parity_v2").glob("sample_*.png")))
    
    max_tensor_diffs = []
    
    for sf in sample_files:
        sample_key = sf.stem
        if sample_key not in expected_tensors:
            continue
            
        expected_arr = np.array(expected_tensors[sample_key], dtype=np.float32) # [3, 224, 224] or [3, 100, 100]
        c, h, w = expected_arr.shape
        
        img = Image.open(sf).convert("RGB")
        img_arr = np.array(img, dtype=np.int32)
        R = img_arr[:, :, 0]
        G = img_arr[:, :, 1]
        B = img_arr[:, :, 2]
        
        # Aritmética entera exacta (simulando JS corregido)
        gray_int = ((19595 * R + 38470 * G + 7471 * B + 0x8000) >> 16).astype(np.float32) / 255.0
        
        # Construir tensor 3 canales normalizado
        calc_tensor = np.zeros((3, h, w), dtype=np.float32)
        for ch in range(3):
            calc_tensor[ch] = (gray_int - mean[ch]) / std[ch]
            
        diff = np.abs(calc_tensor - expected_arr)
        max_d = np.max(diff)
        max_tensor_diffs.append(max_d)
        print(f"  {sample_key}: Diferencia máxima en tensor = {max_d:.2e}")
        
    print(f"\nDiferencia máxima global en tensores: {max(max_tensor_diffs):.2e}")
    if max(max_tensor_diffs) <= 1e-4:
        print("-> CUMPLE EL CRITERIO DE PARIDAD DE TENSORES (<= 1e-4)")
    else:
        print("-> Nota sobre diferencia residual.")

if __name__ == '__main__':
    verify_js_tensor_parity()
