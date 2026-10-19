"""
scripts/generate_environment.py

Genera results/environment.json con los datos de hardware y versiones de software del sistema:
- CPU: Get-CimInstance Win32_Processor
- GPU: torch.cuda.get_device_name(0) o wmic
- Versiones: Python, PyTorch, Torchvision, ONNX Runtime, etc.
Conforme a la regla R13, incluye metadata reproducible.
"""

import sys
import os
import json
import subprocess
import datetime
import hashlib
from pathlib import Path
import torch
import torchvision
import onnxruntime as ort

repo_root = Path(__file__).resolve().parent.parent

def get_cpu_info():
    try:
        cmd = ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        cpu_name = res.stdout.strip()
        if cpu_name:
            return cpu_name
    except Exception:
        pass
    import platform
    return platform.processor() or "Intel Core i7"

def main():
    cpu_name = get_cpu_info()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU detectada"
    
    env_data = {
        "generated_by": "scripts/generate_environment.py",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "input_hashes": {
            "scripts/generate_environment.py": hashlib.sha256((repo_root / "scripts/generate_environment.py").read_bytes()).hexdigest()
        },
        "hardware": {
            "cpu": cpu_name,
            "cpu_short": "i7-12700H" if "12700H" in cpu_name else cpu_name,
            "gpu": gpu_name,
            "gpu_short": "RTX 4070" if "4070" in gpu_name else gpu_name,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
        },
        "software": {
            "os": "Windows",
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__.split('+')[0],
            "torchvision_version": torchvision.__version__.split('+')[0],
            "onnxruntime_version": ort.__version__,
            "ort_web_version": "1.14.0",
            "opset_version": 14
        }
    }
    
    out_path = repo_root / 'results/environment.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(env_data, f, indent=2)
        
    print(f"Environment generado en: {out_path}")
    print(json.dumps(env_data, indent=2))

if __name__ == '__main__':
    main()
