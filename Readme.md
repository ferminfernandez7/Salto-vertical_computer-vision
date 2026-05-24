# Visión Artificial — Estimación de Alturas de Salto (Deep Learning)

## Descripción
Proyecto de **visión artificial y aprendizaje profundo** para la estimación de alturas de saltos verticales a partir de grabaciones de vídeo. Implementación de una interfaz interactiva tipo dashboard para la detección, análisis y evaluación de la capacidad de salto de deportistas de manera automatizada.

El sistema utiliza una red neuronal convolucional (**ResNet50**) entrenada en PyTorch para clasificar fotogramas de vídeo en fases de **contacto** (pies en el suelo) y **vuelo** (en el aire). Mediante la sincronización exacta con datos de plataformas de fuerza (archivos `.csv`), se construyen datasets de entrenamiento etiquetados automáticamente. Los tiempos de vuelo se filtran mediante una ventana móvil temporal para calcular de forma precisa la altura del salto vertical. El proyecto incluye además herramientas de explicabilidad espacial del modelo mediante mapas de activación por gradientes (**Grad-CAM**).

## Contenido
- `app/app.py` — Dashboard principal interactivo en Streamlit que permite la carga de vídeos, el procesamiento con el modelo ResNet50 en tiempo real y la visualización/descarga del vídeo analizado junto a las métricas de salto calculadas.
- `scripts/calcular_saltos.py` — Pipeline de ejecución local por línea de comandos para procesar vídeos de salto, aplicar el modelo convolucional y generar un vídeo anotado final.
- `scripts/entrenar_modelo.py` — Módulo para el entrenamiento y fine-tuning de la red ResNet50, incorporando técnicas de aumentación de datos (jitter, gaussian blur, random erasing) y validación en sets externos.
- `scripts/generar_datasets.py` — Script de sincronización temporal y etiquetado automático que correlaciona fotogramas de vídeo con datos de plataformas de fuerza para la generación de sets de imágenes etiquetadas.
- `scripts/generar_video_gradcam.py` — Herramienta de análisis de interpretabilidad que renderiza mapas Grad-CAM sobre el vídeo original para identificar las regiones espaciales en las que se enfoca el modelo al decidir el estado físico (contacto o vuelo).
- `scripts/procesamiento_saltos.py` — Lógica y algoritmos para el filtrado temporal (filtro de ventana móvil), detección de fases de vuelo válidas, descarte de falsos positivos y cálculo físico de la altura del salto vertical.
- `scripts/recortar.py` — Transformación personalizada de preprocesamiento (`CropFocused`) orientada a recortar y reencuadrar los fotogramas, maximizando el enfoque en la zona de contacto del deportista y el suelo.

## Estructura de Directorios
```text
├── app/                      # Código y recursos del Dashboard interactivo
│   ├── app.py                # Aplicación Streamlit principal
│   └── ...                   # Scripts de soporte para la app
├── datasets/                 # Conjuntos de imágenes organizadas en carpetas por clases (train, val, test)
├── datos/                    # Datos crudos: grabaciones de vídeo y registros de plataformas (.csv)
├── modelos/                  # Pesos y estados guardados del modelo ResNet50 (.pth)
├── outputs/                  # Vídeos resultantes del análisis anotados
└── scripts/                  # Colección de herramientas de desarrollo, entrenamiento y visualización
```

## Tecnologías
`Visión Artificial` · `Deep Learning` · `Python` · `PyTorch` · `Streamlit` · `OpenCV` · `Torchvision` · `Grad-CAM` · `Pandas` · `NumPy`
