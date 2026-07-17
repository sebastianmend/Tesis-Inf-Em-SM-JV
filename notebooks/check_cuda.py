import torch
import sys

def bytes_to_gb(b):
    return f"{b / (1024**3):.2f} GB"

print("="*50)
print("CUDA & HARDWARE INVENTORY REPORT")
print("="*50)
print(f"Python version: {sys.version.split(' ')[0]}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print("-" * 30)
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        
        props = torch.cuda.get_device_properties(i)
        print(f"  Compute Capability: {props.major}.{props.minor}")
        print(f"  Total Memory: {bytes_to_gb(props.total_memory)}")
        
        # Memory stats
        allocated = torch.cuda.memory_allocated(i)
        reserved = torch.cuda.memory_reserved(i)
        print(f"  Memory Allocated: {bytes_to_gb(allocated)}")
        print(f"  Memory Reserved: {bytes_to_gb(reserved)}")
        print(f"  Memory Free (Approx): {bytes_to_gb(props.total_memory - reserved)}")
else:
    print("No CUDA-capable devices found or PyTorch was not compiled with CUDA support.")

print("="*50)
