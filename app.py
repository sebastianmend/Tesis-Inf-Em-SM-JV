import cv2
import numpy as np
import base64
import os
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Cargar modelo ONNX con ruta robusta
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'fer_model_final.onnx')
ort_session = ort.InferenceSession(MODEL_PATH)

# Cargar detector de rostros de OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

emotion_dict = {
    0: "Angry (Enojo)", 1: "Disgust (Asco)", 2: "Fear (Miedo)", 
    3: "Happy (Felicidad)", 4: "Neutral (Neutral)", 5: "Sad (Tristeza)", 6: "Surprise (Sorpresa)"
}

class ImageData(BaseModel):
    image_base64: str

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    # Corrección para Starlette >= 0.28.0 (evita el Error 500)
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/predict")
async def predict_emotion(data: ImageData):
    try:
        # 1. Decodificar Base64 a imagen OpenCV
        encoded_data = data.image_base64.split(',')[1]
        nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # 2. Detección de Rostro
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        
        if len(faces) == 0:
            return {"emotion": "Ningún rostro detectado (Acércate a la cámara)"}
            
        # Tomar el rostro más grande detectado
        (x, y, w, h) = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        face_roi = img[y:y+h, x:x+w]
        
        # 3. Preprocesamiento Matemático Riguroso para ONNX
        face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_gray, (224, 224))
        
        # Duplicar a 3 canales (Grayscale a RGB falso)
        face_3c = np.stack([face_resized]*3, axis=-1)
        
        # Escalar de 0 a 1
        face_norm = face_3c.astype(np.float32) / 255.0
        
        # Normalización ImageNet
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        face_norm = (face_norm - mean) / std
        
        # Transponer de HWC a CHW [3, 224, 224] y añadir batch [1, 3, 224, 224]
        face_tensor = np.transpose(face_norm, (2, 0, 1))
        face_tensor = np.expand_dims(face_tensor, axis=0)
        
        # 4. Inferencia
        ort_inputs = {ort_session.get_inputs()[0].name: face_tensor}
        ort_outs = ort_session.run(None, ort_inputs)
        prediction_idx = np.argmax(ort_outs[0])
        
        return {"emotion": emotion_dict[prediction_idx]}
        
    except Exception as e:
        return {"emotion": f"Error: {str(e)}"}
