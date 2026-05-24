import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torchvision.transforms.functional as F
from recortar import CropFocused

VIDEO_PATH = 'datos/videos/test_natural.mp4'
MODEL_PATH = 'modelos/resnet50_v2.pth'
OUTPUT_PATH = 'outputs/pred_testnatural_v2.mp4'

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

preprocess = transforms.Compose([
    CropFocused(top_pct=0.15, left_pct=0.25, right_pct=0.25),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

model = models.resnet50(weights=None)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

target_layers = [model.layer4[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

print(f"Abriendo vídeo: {VIDEO_PATH}")
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Error: No se pudo encontrar o abrir el vídeo.")
else:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

    print(f"Procesando {total_frames} frames con Grad-CAM a {fps} FPS...")
    count = 0
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: 
                break 

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            input_tensor = preprocess(pil_img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                confianza, preds = torch.max(probs, 1)
                idx_prediccion = preds.item()
                confianza_pct = confianza.item() * 100

            grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
            
            h, w = frame.shape[:2]
            top = int(h * 0.15)
            left = int(w * 0.25)
            crop_h = h - top
            crop_w = w - left - int(w * 0.25)
            
            grayscale_cam_resized = cv2.resize(grayscale_cam, (crop_w, crop_h))

            rgb_img_float = np.float32(img_rgb) / 255.0
            cropped_img_float = rgb_img_float[top:top+crop_h, left:left+crop_w]
            
            cam_cropped = show_cam_on_image(cropped_img_float, grayscale_cam_resized, use_rgb=True)
            
            cam_image_rgb = img_rgb.copy()
            cam_image_rgb[top:top+crop_h, left:left+crop_w] = cam_cropped
            
            cam_image_bgr = cv2.cvtColor(cam_image_rgb, cv2.COLOR_RGB2BGR)
            cv2.rectangle(cam_image_bgr, (left, top), (left+crop_w, top+crop_h), (0, 255, 255), 2)

            if idx_prediccion == 0:
                text = f"CONTACTO ({confianza_pct:.1f}%)"
                color_fondo = (0, 200, 0)
            else:
                text = f"VUELO ({confianza_pct:.1f}%)"
                color_fondo = (0, 0, 255)

            font_scale = width / 550
            thickness = max(2, int(font_scale * 2))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            x = (width - tw) // 2
            y = height - int(height * 0.1)
            
            cv2.rectangle(cam_image_bgr, (x - 20, y - th - 20), (x + tw + 20, y + 20), color_fondo, -1)
            cv2.putText(cam_image_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), thickness + 4)
            cv2.putText(cam_image_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness)

            out.write(cam_image_bgr)
            count += 1

            if count % 10 == 0 or count == total_frames: 
                print(f"Frame {count}/{total_frames} ({(count/total_frames)*100:.1f}%)", end='\r')

    except KeyboardInterrupt:
        print("\nProcesamiento interrumpido manualmente.")
    finally:
        cap.release()
        out.release()
        print(f"\nVideo guardado con Grad-CAM en: {OUTPUT_PATH}")
