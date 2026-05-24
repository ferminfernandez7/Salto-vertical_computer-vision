import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os
from procesamiento_saltos import procesar_vector_predicciones
from recortar import CropFocused

VIDEO_PATH = 'datos/videos/salto_test.mp4'
MODEL_PATH = 'modelos/resnet50.pth'
OUTPUT_PATH = 'outputs/prediccion_resnet50_limpia_final.mp4'

FPS_VIDEO = None
WINDOW_SIZE = 5
MIN_VUELO_MS = 200


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

preprocess = transforms.Compose([
    CropFocused(top_pct=0.15, left_pct=0.25, right_pct=0.25),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Error abriendo vídeo")
else:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_original = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_real = FPS_VIDEO if FPS_VIDEO else fps_original

    print(f"--- PASADA 1: Inferencia en {total_frames} frames ---")
    predicciones_crudas = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_tensor = preprocess(Image.fromarray(img_rgb)).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            _, preds = torch.max(outputs, 1)
            predicciones_crudas.append(preds.item())
            
    cap.release()
    
    print("\n--- PASADA 2: Filtrando señal... ---")
    predicciones_limpias, saltos = procesar_vector_predicciones(
        predicciones_crudas, fps=fps_real, window_size=WINDOW_SIZE, min_vuelo_ms=MIN_VUELO_MS
    )
    
    print(f"Detectados {len(saltos)} saltos válidos:")
    for i, s in enumerate(saltos):
        print(f" Salto {i+1}: {s['tiempo_vuelo_s']:.2f}s -> Altura: {s['altura_cm']:.1f} cm")

    print("--- PASADA 3: Renderizando vídeo ---")
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps_original, (width, height))
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        if count < len(predicciones_limpias):
            estado = predicciones_limpias[count]
            text = "CONTACTO" if estado == 0 else "VUELO"
            color_fondo = (0, 200, 0) if estado == 0 else (0, 0, 255)
                
            texto_salto = ""
            for i, s in enumerate(saltos):
                if s['frame_despegue'] <= count <= s['frame_aterrizaje']:
                    texto_salto = f"Salto {i+1} | Altura: {s['altura_cm']:.1f} cm"
                    break
            
            # Dibujar rectangulo
            font_scale = width / 600
            thick = max(2, int(font_scale * 2))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            x = (width - tw) // 2
            y = height - int(height * 0.1)
            
            cv2.rectangle(frame, (x-20, y-th-20), (x+tw+20, y+20), color_fondo, -1)
            cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thick)
            
            # Dibujar información cinemática 
            if texto_salto:
                (tw2, th2), _ = cv2.getTextSize(texto_salto, cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.8, thick)
                cv2.putText(frame, texto_salto, ((width-tw2)//2, int(height*0.1)), 
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.8, (0,255,255), thick)
                
        out.write(frame)
        count += 1
        print(f"Render: {count}/{total_frames}", end='\r')

    cap.release()
    out.release()
    print(f"\n¡Listo! Vídeo limpio guardado en: {OUTPUT_PATH}")
