import torch
import sys

def main():
    # Códigos ANSI para colores
    GREEN = '\033[92m'
    RED = '\033[91m'
    RESET = '\033[0m'
    
    if torch.cuda.is_available():
        print(f"{GREEN}¡ÉXITO! PyTorch ha detectado la GPU y CUDA correctamente.{RESET}")
        print(f"Versión de PyTorch: {torch.__version__}")
        print(f"Versión de CUDA compilada: {torch.version.cuda}")
        try:
            print(f"Tarjeta gráfica detectada: {torch.cuda.get_device_name(0)}")
        except Exception as e:
            print(f"Error al leer la GPU: {e}")
    else:
        print(f"{RED}¡ERROR! PyTorch NO detecta la GPU. La instalación de los binarios de NVIDIA falló o falta configuración.{RESET}")
        sys.exit(1)

if __name__ == "__main__":
    main()
