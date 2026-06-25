import json
import traceback

try:
    with open('notebooks/eda_comparativo_fer.ipynb', encoding='utf-8') as f:
        nb = json.load(f)

    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code' and 'def show_face_wall' in ''.join(c.get('source', [])):
            source = c.get('source', [])
            
            new_source = []
            new_source.append('# Asegurar dependencias y variables globales si se corre la celda aislada\n')
            new_source.append('if "DATASETS" not in globals():\n')
            new_source.append('    from pathlib import Path\n')
            new_source.append('    import cv2, pandas as pd, numpy as np, matplotlib.pyplot as plt\n')
            new_source.append('    BASE_DIR = Path("../data").resolve()\n')
            new_source.append('    DATASETS = {\n')
            new_source.append('        "FER-2013": BASE_DIR / "FER-2013",\n')
            new_source.append('        "CK+": BASE_DIR / "CK+",\n')
            new_source.append('        "AffectNet": BASE_DIR / "AffectNet",\n')
            new_source.append('        "RAF-DB": BASE_DIR / "RAF-DB",\n')
            new_source.append('        "KDEF": BASE_DIR / "kdef-dataset"\n')
            new_source.append('    }\n')
            new_source.append('\n')
            
            for line in source:
                if 'fig, axes = plt.subplots' in line:
                    line = line.replace('figsize=(15, 3 * len(valid_datasets)))', 'figsize=(15, 3 * len(valid_datasets)), squeeze=False)')
                    new_source.append(line)
                elif 'if len(valid_datasets) == 1:' in line:
                    pass
                elif 'axes = np.array([axes])' in line:
                    pass
                else:
                    new_source.append(line)
                    
            c['outputs'] = []
            c['source'] = new_source
            break

    with open('notebooks/eda_comparativo_fer.ipynb', 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print("Updated successfully")
except Exception as e:
    print("Error:", e)
    traceback.print_exc()
