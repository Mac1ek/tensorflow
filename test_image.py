"""
Prosty test predykcji na zdjeciu
Uruchom: python test_image.py <sciezka_do_obrazu>
"""

import sys
import os
import numpy as np
from PIL import Image

# Import modulow projektu
import fashion_model as tf_module
import prediction as pred


def test_with_fashion_mnist_image():
    """Test z przykladowym obrazem z Fashion-MNIST"""
    print("\n" + "="*70)
    print("TEST PREDYKCJI - OBRAZ Z FASHION-MNIST")
    print("="*70)
    
    # Wczytaj Fashion-MNIST
    print("\nWczytywanie Fashion-MNIST...")
    (_, _), (x_test, y_test) = tf_module.load_fashion_mnist()
    
    # Wybierz losowy obraz
    idx = np.random.randint(0, len(x_test))
    test_image = x_test[idx]
    true_label = y_test[idx]
    
    print(f"Wybrany obraz: indeks {idx}")
    print(f"Prawdziwa etykieta: {tf_module.CLASS_NAMES[true_label]}")
    
    # Zapisz obraz jako plik PNG
    img = Image.fromarray(test_image)
    img.save('test_image.png')
    print("Zapisano jako: test_image.png")
    
    # Wczytaj model
    print("\nWczytywanie modelu...")
    try:
        model = tf_module.load_trained_model('models/fashion_mnist_model.keras')
    except FileNotFoundError:
        print("BLAD: Model nie istnieje. Najpierw wytrenuj model:")
        print("  python main.py train --epochs 50")
        return
    
    # Predykcja
    print("\nWykonywanie predykcji...")
    predicted_class, confidence, probabilities = pred.predict_single_image(
        model, 'test_image.png', show_visualization=False
    )
    
    # Wynik
    print("\n" + "="*70)
    print("WYNIK PREDYKCJI")
    print("="*70)
    print(f"Prawdziwa klasa:    {tf_module.CLASS_NAMES[true_label]}")
    print(f"Przewidziana klasa: {tf_module.CLASS_NAMES[predicted_class]}")
    print(f"Pewnosc:            {confidence*100:.2f}%")
    
    if predicted_class == true_label:
        print("\n? POPRAWNA PREDYKCJA!")
    else:
        print("\n? BLEDNA PREDYKCJA!")
    
    print("\nTop 3 prawdopodobienstwa:")
    top_3_idx = np.argsort(probabilities)[-3:][::-1]
    for i, idx in enumerate(top_3_idx, 1):
        print(f"  {i}. {tf_module.CLASS_NAMES[idx]:<15} {probabilities[idx]*100:5.2f}%")
    
    print("="*70)


def test_with_custom_image(image_path):
    """Test z wlasnym obrazem"""
    print("\n" + "="*70)
    print(f"TEST PREDYKCJI - WLASNY OBRAZ")
    print("="*70)
    
    # Sprawdz czy plik istnieje
    if not os.path.exists(image_path):
        print(f"BLAD: Plik nie istnieje: {image_path}")
        return
    
    print(f"Obraz: {image_path}")
    
    # Wczytaj model
    print("\nWczytywanie modelu...")
    try:
        model = tf_module.load_trained_model('models/fashion_mnist_model.keras')
    except FileNotFoundError:
        print("BLAD: Model nie istnieje. Najpierw wytrenuj model:")
        print("  python main.py train --epochs 50")
        return
    
    # Predykcja
    print("\nWykonywanie predykcji...")
    predicted_class, confidence, probabilities = pred.predict_single_image(
        model, image_path, show_visualization=False
    )
    
    # Pokaz top 5
    print("\nTop 5 prawdopodobienstwa:")
    top_5_idx = np.argsort(probabilities)[-5:][::-1]
    for i, idx in enumerate(top_5_idx, 1):
        bar = '?' * int(probabilities[idx] * 30)
        print(f"  {i}. {tf_module.CLASS_NAMES[idx]:<15} {probabilities[idx]*100:5.2f}% {bar}")
    
    print("\n" + "="*70)


def create_sample_images():
    """Tworzy przykladowe obrazy z Fashion-MNIST do testow"""
    print("\n" + "="*70)
    print("TWORZENIE PRZYKLADOWYCH OBRAZOW")
    print("="*70)
    
    # Wczytaj Fashion-MNIST
    (_, _), (x_test, y_test) = tf_module.load_fashion_mnist()
    
    # Utworz katalog
    os.makedirs('sample_images', exist_ok=True)
    
    # Zapisz po 2 obrazy z kazdej klasy
    for class_idx in range(10):
        # Znajdz obrazy tej klasy
        indices = np.where(y_test == class_idx)[0]
        
        # Wybierz 2 losowe
        selected = np.random.choice(indices, 2, replace=False)
        
        for i, idx in enumerate(selected):
            img = Image.fromarray(x_test[idx])
            filename = f"sample_images/{tf_module.CLASS_NAMES[class_idx]}_sample_{i+1}.png"
            img.save(filename)
            print(f"Zapisano: {filename}")
    
    print("\n" + "="*70)
    print("Utworzono 20 przykladowych obrazow w katalogu: sample_images/")
    print("Uzyj ich do testow:")
    print("  python test_image.py sample_images/Spodnie_sample_1.png")
    print("="*70)


def main():
    """Glowna funkcja"""
    print("="*70)
    print("TEST PREDYKCJI NA ZDJECIU")
    print("="*70)
    
    if len(sys.argv) > 1:
        # Test z podanym obrazem
        if sys.argv[1] == '--create-samples':
            create_sample_images()
        else:
            test_with_custom_image(sys.argv[1])
    else:
        # Test z Fashion-MNIST
        print("\nTryb 1: Test z losowym obrazem Fashion-MNIST")
        print("Tryb 2: Test z wlasnym obrazem")
        print("Tryb 3: Utworz przykladowe obrazy")
        print()
        
        choice = input("Wybierz tryb (1/2/3) [1]: ").strip() or "1"
        
        if choice == "1":
            test_with_fashion_mnist_image()
        elif choice == "2":
            image_path = input("Podaj sciezke do obrazu: ").strip()
            test_with_custom_image(image_path)
        elif choice == "3":
            create_sample_images()
        else:
            print("Nieprawidlowy wybor")


if __name__ == "__main__":
    main()
