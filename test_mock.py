from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import cv2

DATASETS = {
    "FER-2013": Path("FER-2013_mock")
}
DATASETS["FER-2013"].mkdir(exist_ok=True)
(DATASETS["FER-2013"] / "surprise").mkdir(exist_ok=True)
with open(DATASETS["FER-2013"] / "surprise" / "img1.jpg", "wb") as f: f.write(b"")

def show_face_wall(emotion="Surprise", target_datasets=["FER-2013", "CK+", "AffectNet", "RAF-DB", "KDEF"], n_images=5):
    valid_datasets = [d for d in target_datasets if DATASETS.get(d) and DATASETS[d].exists()]
    if not valid_datasets:
        print("No se encontraron los datasets especificados.")
        return

    fig, axes = plt.subplots(len(valid_datasets), n_images, figsize=(15, 3 * len(valid_datasets)))
    fig.suptitle(f'Muro de Rostros: Comparativa de Emoción "{emotion}"', fontsize=20, y=1.05)
    
    if len(valid_datasets) == 1:
        axes = np.array([axes])
        
    for i, dataset_name in enumerate(valid_datasets):
        path = DATASETS[dataset_name]
        emotion_imgs = []
        
        # -----------------------------
        # RAF-DB
        # -----------------------------
        if dataset_name == "RAF-DB":
            pass # skip for mock
        # -----------------------------
        # Default (FER-2013, AffectNet, CK+, KDEF)
        # -----------------------------
        else:
            search_term = emotion.lower()
            if dataset_name == "CK+":
                ckplus_inv = {"Angry": "anger", "Disgust": "disgust", "Fear": "fear", "Happy": "happy", "Sad": "sadness", "Surprise": "surprise"}
                search_term = ckplus_inv.get(emotion, emotion.lower())
            elif dataset_name == "AffectNet" and emotion == "Angry":
                search_term = "anger"
                
            for img_path in path.rglob('*.*'):
                if img_path.suffix.lower() in ['.jpg', '.png']:
                    path_str = str(img_path).lower()
                    if f"/{search_term}/" in path_str or f"\\{search_term}\\" in path_str:
                        emotion_imgs.append(img_path)
                        if len(emotion_imgs) >= n_images * 2:
                            break
                            
        if len(emotion_imgs) > 0:
            sample = np.random.choice(emotion_imgs, min(n_images, len(emotion_imgs)), replace=False)
            for j in range(n_images):
                ax = axes[i, j]
                if j < len(sample):
                    try:
                        img = cv2.imread(str(sample[j]))
                        if img is not None:
                            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            ax.imshow(img)
                        else:
                            ax.text(0.5, 0.5, 'Error cv2', ha='center', va='center')
                    except Exception as e:
                        ax.text(0.5, 0.5, f'Error {e}', ha='center', va='center')
                ax.axis('off')
                if j == 0:
                    ax.set_title(f"{dataset_name}", fontsize=14, loc='left', pad=10)
        else:
            for j in range(n_images):
                axes[i, j].axis('off')
            axes[i, 0].set_title(f"{dataset_name} (No encontradas)", fontsize=14, loc='left', pad=10)
                    
    plt.tight_layout()
    # plt.show()

show_face_wall(emotion="Surprise")
print("Done!")
