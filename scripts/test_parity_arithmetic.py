import numpy as np
from PIL import Image
from pathlib import Path
import json

def test_arithmetic_parity():
    # 1. Probar la fórmula entera en un grid amplio de RGB
    print("=== TEST DE PARIDAD MATEMÁTICA PIL vs ARITMÉTICA ENTERA ===")
    
    # Generar muestras sintéticas aleatorias y extremas
    np.random.seed(42)
    rgb_samples = np.random.randint(0, 256, (100000, 3), dtype=np.uint8)
    
    # Fórmula PIL real en C: (19595*R + 38470*G + 7471*B + 0x8000) >> 16
    R = rgb_samples[:, 0].astype(np.int32)
    G = rgb_samples[:, 1].astype(np.int32)
    B = rgb_samples[:, 2].astype(np.int32)
    
    gray_formula_c = ((19595 * R + 38470 * G + 7471 * B + 0x8000) >> 16).astype(np.uint8)
    
    # Fórmula JS flotante aproximada: (0.299*R + 0.587*G + 0.114*B) / 255.0
    gray_js_float = (0.299 * R + 0.587 * G + 0.114 * B) / 255.0
    gray_pil_uint8_from_float = np.round(0.299 * R + 0.587 * G + 0.114 * B).astype(np.uint8)
    
    # Evaluar con PIL real
    pil_grays = []
    for rgb in rgb_samples[:10000]: # 10,000 píxeles con PIL
        img = Image.fromarray(rgb.reshape(1, 1, 3), mode='RGB')
        g = np.array(img.convert('L'))[0, 0]
        pil_grays.append(g)
    pil_grays = np.array(pil_grays, dtype=np.uint8)
    
    matches_c = np.sum(gray_formula_c[:10000] == pil_grays)
    print(f"Coincidencia de fórmula entera C ((19595*R+38470*G+7471*B+0x8000)>>16) con PIL: {matches_c}/10000 ({matches_c/100:.2f}%)")
    
    matches_float = np.sum(gray_pil_uint8_from_float[:10000] == pil_grays)
    print(f"Coincidencia de float redondeado (round(0.299*R+0.587*G+0.114*B)) con PIL: {matches_float}/10000 ({matches_float/100:.2f}%)")

    # 2. Evaluar sobre las 6 imágenes de prueba en preprocessing_parity_v2
    sample_dir = Path("preprocessing_parity_v2")
    if sample_dir.exists():
        sample_files = sorted(list(sample_dir.glob("sample_*.png")))
        print(f"\nEvaluando en {len(sample_files)} imágenes reales:")
        for sf in sample_files:
            img = Image.open(sf).convert("RGB")
            img_arr = np.array(img, dtype=np.int32)
            R_img = img_arr[:, :, 0]
            G_img = img_arr[:, :, 1]
            B_img = img_arr[:, :, 2]
            
            gray_calc = ((19595 * R_img + 38470 * G_img + 7471 * B_img + 0x8000) >> 16).astype(np.uint8)
            gray_pil = np.array(img.convert("L"), dtype=np.uint8)
            
            diff = np.abs(gray_calc.astype(np.int32) - gray_pil.astype(np.int32))
            max_d = np.max(diff)
            n_diff = np.sum(diff > 0)
            total_px = diff.size
            print(f"  {sf.name}: Diferencia máxima = {max_d}, Píxeles discrepantes = {n_diff}/{total_px} ({(1 - n_diff/total_px)*100:.4f}% coincidencia)")

if __name__ == '__main__':
    test_arithmetic_parity()
