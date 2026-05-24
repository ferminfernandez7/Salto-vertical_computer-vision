import cv2
import random
import pandas as pd
import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms
import torchvision.transforms.functional as F
from recortar import CropFocused

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

### PARAMETROS ###
SEED = 742
DATA_DIR = 'datasets/train-val_ext1-3'
TEST_DIR = 'datasets/test_ext' 
MODEL_SAVE_PATH = 'modelos/resnet50_v3.pth' 
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

data_transforms = {
    'train': transforms.Compose([
        CropFocused(top_pct=0.15, left_pct=0.25, right_pct=0.25),
        
        transforms.Resize((224, 224)), 
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.4, hue=0.2),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3),
        
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.2, scale=(0.05, 0.2)),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        CropFocused(top_pct=0.15, left_pct=0.25, right_pct=0.25),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

if __name__ == '__main__':
    set_seed()
    print(f"DISPOSITIVO: {DEVICE}")

    image_datasets = {x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x]) 
                    for x in ['train', 'val']}

    dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=BATCH_SIZE, 
                                                shuffle=(x == 'train'), num_workers=4) 
                for x in ['train', 'val']}

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes

    print(f"Clases detectadas: {class_names}")
    print(f"Imágenes en Train: {dataset_sizes['train']} | En Val: {dataset_sizes['val']}")


    # Modelo preentrenado ResNet50
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    # Congelamos toda la red por defecto
    for param in model.parameters():
        param.requires_grad = False

    # Descongelamos el último bloque convolucional (layer4) y la capa final (fc)
    for name, param in model.named_parameters():
        if "layer4" in name or "fc" in name:
            param.requires_grad = True

    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)

    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

    # Bucle de train
    best_acc = 0.0 # Guardaremos la mejor precisión

    for epoch in range(NUM_EPOCHS):
        print(f'\nÉpoca {epoch+1}/{NUM_EPOCHS}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Modelo en modo entrenamiento
            else:
                model.eval()   # Modelo en modo evaluación

            running_loss = 0.0
            running_corrects = 0
            
            # Iterar sobre los datos
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad() # Limpiar gradientes

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase.upper()} -> Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}')

            # Guardar el modelo si mejora en validación
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(model.state_dict(), MODEL_SAVE_PATH)
                print("Nuevo mejor modelo guardado")

    print(f'\nEntrenamiento completado. Mejor Accuracy en Val: {best_acc:.4f}')


    # EVALUAR EN TEST
    # Rescatamos el mejor modelo
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    model.eval()

    # Preparamos el DataLoader
    test_dataset = datasets.ImageFolder(TEST_DIR, data_transforms['val'])
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    corrects = 0
    total = 0

    # Calculamos resultados en TEST
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            corrects += torch.sum(preds == labels.data)
            total += inputs.size(0)

    test_acc = corrects.double() / total
    print(f"Precisión Final en TEST: {test_acc:.4f} ({int(corrects)} aciertos de {total} imágenes)")

