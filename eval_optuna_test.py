from utils_hpo import (
    seed_everything, device, build_fresh_hybrid_v2
)
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, matthews_corrcoef, cohen_kappa_score

def evaluate_model(model, dataloader, dataset_name):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if hasattr(outputs, 'logits'): outputs = outputs.logits
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    f1_mac = f1_score(all_labels, all_preds, average='macro')
    f1_wei = f1_score(all_labels, all_preds, average='weighted')
    mcc = matthews_corrcoef(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, digits=4)
    
    print(f"\\n--- Resultados para {dataset_name} ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Macro: {f1_mac:.4f}")
    print(f"F1 Weighted: {f1_wei:.4f}")
    print(f"MCC: {mcc:.4f}")
    print(f"Kappa: {kappa:.4f}")
    print("Classification Report:")
    print(report)

seed_everything(42)
model = build_fresh_hybrid_v2("models/temp_hibrido_v2.pth")
model.load_state_dict(torch.load('models/best_ft_hibrido_v2_optuna.pth', map_location=device))
model = model.to(device)

test_transform_eff = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_dataset_raf = datasets.ImageFolder(root='data/RAF-DB/DATASET/test', transform=test_transform_eff)
test_loader_raf = DataLoader(test_dataset_raf, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

test_dataset_fer = datasets.ImageFolder(root='data/FER-2013/test', transform=test_transform_eff)
test_loader_fer = DataLoader(test_dataset_fer, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

if __name__ == '__main__':
    evaluate_model(model, test_loader_raf, "RAF-DB Test (Optuna Trial 2)")
    evaluate_model(model, test_loader_fer, "FER-2013 Test (Optuna Trial 2)")
