import streamlit as st
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os
import tempfile
import subprocess

from procesamiento_saltos import procesar_vector_predicciones
from recortar import CropFocused

st.set_page_config(page_title="Calculadora alturas de salto", layout="wide")

st.title("Calculadora alturas de salto")
st.markdown("Sube un vídeo y se calculará la altura de los saltos realizados.")

WINDOW_SIZE = 5
MIN_VUELO_MS = 200

@st.cache_resource
def load_model():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_path = 'modelos/resnet50_v2.pth'
    
    preprocess = transforms.Compose([
        CropFocused(top_pct=0.15, left_pct=0.25, right_pct=0.25),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    return model, preprocess, device

try:
    model, preprocess, device = load_model()
    st.success("Modelo ResNet50 cargado correctamente.")
except Exception as e:
    st.error(f"Error cargando el modelo: {e}")
    st.stop()

uploaded_file = st.file_uploader("Selecciona un vídeo de salto", type=["mp4", "mov", "avi"])

st.sidebar.header("⚙️ Ajustes")
fps_manual = st.sidebar.number_input(
    "FPS del video original", 
    value=0, min_value=0, step=1,
    help="Dejar en 0 para auto-detectar. Si el vídeo está en cámara lenta, escribe los FPS originales, como 120 o 240."
)

if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_file.read())
    video_path = tfile.name
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Vídeo Original")
        st.video(video_path)
    
    if st.button("Procesar Video"):
        with st.spinner("Procesando vídeo con el modelo..."):
            cap = cv2.VideoCapture(video_path)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps_original = cap.get(cv2.CAP_PROP_FPS)
            fps_real = fps_manual if fps_manual > 0 else fps_original
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            predicciones_crudas = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                input_tensor = preprocess(Image.fromarray(img_rgb)).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    outputs = model(input_tensor)
                    _, preds = torch.max(outputs, 1)
                    predicciones_crudas.append(preds.item())
                    
                count += 1
                if count % 10 == 0:
                    progress = min(count / total_frames, 1.0)
                    progress_bar.progress(progress)
                    status_text.text(f"Procesado: {count}/{total_frames} frames")
                    
            cap.release()
            progress_bar.progress(1.0)
            status_text.text("Calculando alturas...")
            
            predicciones_limpias, saltos = procesar_vector_predicciones(
                predicciones_crudas, fps=fps_real, window_size=WINDOW_SIZE, min_vuelo_ms=MIN_VUELO_MS
            )
            
            status_text.text("Renderizando vídeo de salida...")
            progress_bar.progress(0)
            
            output_temp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            out_path_temp = output_temp.name
            output_temp.close()
            
            out = cv2.VideoWriter(out_path_temp, cv2.VideoWriter_fourcc(*'avc1'), fps_original, (width, height))
            
            cap = cv2.VideoCapture(video_path)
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
                    
                    font_scale = max(0.5, width / 600)
                    thick = max(2, int(font_scale * 2))
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
                    x = (width - tw) // 2
                    y = height - int(height * 0.1)
                    
                    cv2.rectangle(frame, (x-20, y-th-20), (x+tw+20, y+20), color_fondo, -1)
                    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thick)
                    
                    if texto_salto:
                        (tw2, th2), _ = cv2.getTextSize(texto_salto, cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.8, thick)
                        cv2.putText(frame, texto_salto, ((width-tw2)//2, int(height*0.1)), 
                                    cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.8, (0,255,255), thick)
                        
                out.write(frame)
                count += 1
                if count % 10 == 0:
                    progress = min(count / total_frames, 1.0)
                    progress_bar.progress(progress)
            
            cap.release()
            out.release()
            
            status_text.text("Convirtiendo formato de vídeo para mostrar en web...")
            
            final_output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
            
            try:
                subprocess.run(['ffmpeg', '-y', '-i', out_path_temp, '-vcodec', 'libx264', final_output_path], 
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                video_to_show = final_output_path
            except Exception as e:
                video_to_show = out_path_temp
                
            progress_bar.empty()
            status_text.empty()
            st.success("¡Procesamiento finalizado!")
            
            with col2:
                st.markdown("### Vídeo Procesado")
                st.video(video_to_show)
            
            st.markdown("### Resultados de los Saltos")
            if saltos:
                for i, s in enumerate(saltos):
                    st.metric(label=f"Salto {i+1}", value=f"{s['altura_cm']:.1f} cm", delta=f"{s['tiempo_vuelo_s']:.2f}s (vuelo)", delta_color="off")
            else:
                st.warning("No se detectaron saltos válidos en el vídeo.")
