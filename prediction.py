"""
Modul do predykcji na nowych obrazach Fashion-MNIST
Umozliwia klasyfikacje pojedynczych obrazow oraz wsadowa predykcje
"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import fashion_model
CLASS_NAMES = fashion_model.CLASS_NAMES


def load_trained_model(model_path='models/fashion_mnist_model.keras'):
    """Wczytuje wytrenowany model z pliku"""
    return fashion_model.load_trained_model(model_path)


def preprocess_image(image_path, target_size=(28, 28)):
    """Przygotowuje obraz do predykcji"""
    img = Image.open(image_path).convert('L')
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    img_array = np.array(img)
    
    if np.mean(img_array) > 127:
        img_array = 255 - img_array
    
    img_array = img_array.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=-1)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def predict_single_image(model, image_path, show_visualization=True):
    """Wykonuje predykcje dla pojedynczego obrazu"""
    img_array = preprocess_image(image_path)
    predictions = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]
    
    print("\n" + "="*60)
    print(f"PREDYKCJA DLA OBRAZU: {os.path.basename(image_path)}")
    print("="*60)
    print(f"Przewidziana klasa: {CLASS_NAMES[predicted_class]}")
    print(f"Pewnosc predykcji: {confidence*100:.2f}%")
    print("="*60)
    
    return predicted_class, confidence, predictions[0]


print("Modul predykcji zaladowany")
