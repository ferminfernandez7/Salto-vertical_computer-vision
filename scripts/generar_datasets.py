import cv2
import pandas as pd
import os
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"DISPOSITIVO: {DEVICE}")

### PARAMETROS ###
VIDEO_PATH = 'datos/videos/vid1.mp4'
CSV_PATH = 'datos/plataformas/1.csv'
OUTPUT = 'dataset_1'
OFFSET = 1.639 # (T_csv - T_video)
UMBRAL_FUERZA = 5.0


def etiquetar_frames(video_path, csv_path, output, offset, umbral_fuerza):
    # Crear carpetas 
    DIRS = {'contacto': f'datasets/{output}/contacto', 'vuelo': f'datasets/{output}/vuelo'}
    for ruta in DIRS.values():
        if not os.path.exists(ruta):
            os.makedirs(ruta)

    # 1. Cargar CSV
    df = pd.read_csv(csv_path, header=0, delimiter=';', decimal=',') 
    
    # 2. Cargar Video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Calcular el tiempo de cada frame y en el CSV
        tiempo_video = frame_count / fps
        tiempo_real_fuerza = tiempo_video + offset #sincronizar

        # Buscar la fuerza en ese instante
        idx_cercano = (df['Time'] - tiempo_real_fuerza).abs().idxmin()
        fuerza_actual = df.loc[idx_cercano, 'Z Left']

        # Clasificar frame
        estado = "vuelo"
        if fuerza_actual > umbral_fuerza:
            estado = "contacto"

        # Guardar imagen
        nombre_img = f"frame_{frame_count:05d}_{estado}.jpg"
        ruta_guardado = os.path.join(DIRS[estado], nombre_img)
        cv2.imwrite(ruta_guardado, frame)

        # Progreso
        if frame_count % 100 == 0:
            print(f"Completado: {frame_count}/{total_frames}", end='\r')

        frame_count += 1

    cap.release()
    print("\nEtiquetado completado")

etiquetar_frames(video_path=VIDEO_PATH, csv_path=CSV_PATH, output=OUTPUT, offset=OFFSET, umbral_fuerza=UMBRAL_FUERZA)