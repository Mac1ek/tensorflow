"""
Modul glowny do klasyfikacji odziezy Fashion-MNIST
Wykorzystuje gleboka Konwolucyjna Siec Neuronowa (CNN)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np
import os


# Nazwy klas w zbiorze Fashion-MNIST
CLASS_NAMES = [
    'T-shirt/top',
    'Spodnie',
    'Pulower',
    'Sukienka',
    'Plaszcz',
    'Sandal',
    'Koszula',
    'Sneaker',
    'Torba',
    'Botki'
]


def load_fashion_mnist():
    """
    Wczytuje zbior danych Fashion-MNIST
    
    Returns:
        tuple: (x_train, y_train), (x_test, y_test) - dane treningowe i testowe
    """
    print("Wczytywanie zbioru Fashion-MNIST...")
    fashion_mnist = keras.datasets.fashion_mnist
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    
    print(f"Rozmiar zbioru treningowego: {x_train.shape[0]} obrazow")
    print(f"Rozmiar zbioru testowego: {x_test.shape[0]} obrazow")
    print(f"Wymiary obrazu: {x_train.shape[1]}x{x_train.shape[2]}")
    
    return (x_train, y_train), (x_test, y_test)


def preprocess_data(x_train, y_train, x_test, y_test, validation_split=0.2):
    """
    Przygotowuje dane do treningu:
    - Normalizacja wartosci pikseli do zakresu [0, 1]
    - Dodanie wymiaru kanalu (dla CNN)
    - Podzial na zbior treningowy i walidacyjny
    
    Args:
        x_train: obrazy treningowe
        y_train: etykiety treningowe
        x_test: obrazy testowe
        y_test: etykiety testowe
        validation_split: proporcja danych walidacyjnych (domyslnie 20%)
    
    Returns:
        tuple: (x_train, y_train), (x_val, y_val), (x_test, y_test)
    """
    print("\nPrzygotowanie danych...")
    
    # Normalizacja pikseli do zakresu [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Dodanie wymiaru kanalu (28, 28) -> (28, 28, 1)
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    
    # Podzial na zbior treningowy i walidacyjny
    val_size = int(len(x_train) * validation_split)
    
    x_val = x_train[:val_size]
    y_val = y_train[:val_size]
    x_train = x_train[val_size:]
    y_train = y_train[val_size:]
    
    print(f"Zbior treningowy: {x_train.shape[0]} obrazow")
    print(f"Zbior walidacyjny: {x_val.shape[0]} obrazow")
    print(f"Zbior testowy: {x_test.shape[0]} obrazow")
    
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def create_deep_cnn_model(input_shape=(28, 28, 1), num_classes=10):
    """
    Tworzy gleboka architekture CNN z 5 blokami konwolucyjnymi
    
    Architektura:
    - 5 blokow Conv2D + BatchNormalization + MaxPooling + Dropout
    - Warstwy geste z regularyzacja Dropout
    - Warstwa wyjsciowa Softmax
    
    Args:
        input_shape: wymiary obrazu wejsciowego
        num_classes: liczba klas do klasyfikacji
    
    Returns:
        model: skompilowany model Keras
    """
    print("\nBudowanie glebok iej architektury CNN...")
    
    model = models.Sequential([
        # Blok konwolucyjny 1
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Blok konwolucyjny 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Blok konwolucyjny 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),
        
        # Blok konwolucyjny 4
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        
        # Blok konwolucyjny 5
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        # Warstwy w pelni polaczone
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        # Warstwa wyjsciowa
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Kompilacja modelu
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nArchitektura modelu:")
    model.summary()
    
    return model


def train_model(model, x_train, y_train, x_val, y_val, 
                epochs=50, batch_size=64, model_save_path='models/fashion_mnist_model.keras'):
    """
    Trenuje model z callback'ami do monitorowania i zapisywania
    
    Args:
        model: model do wytrenowania
        x_train, y_train: dane treningowe
        x_val, y_val: dane walidacyjne
        epochs: liczba epok (domyslnie 50)
        batch_size: rozmiar batcha (domyslnie 64)
        model_save_path: sciezka do zapisu najlepszego modelu
    
    Returns:
        history: obiekt History zawierajacy historie treningu
    """
    print(f"\nRozpoczecie treningu modelu...")
    print(f"Liczba epok: {epochs}")
    print(f"Rozmiar batcha: {batch_size}")
    
    # Utworzenie katalogu na model jesli nie istnieje
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Callback'i do monitorowania treningu
    callbacks = [
        # Zapisywanie najlepszego modelu
        keras.callbacks.ModelCheckpoint(
            model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        
        # Early stopping - zatrzymanie gdy brak poprawy
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Redukcja learning rate gdy brak poprawy
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Trening modelu
    history = model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    print("\nTrening zakonczony!")
    
    return history


def load_trained_model(model_path='models/fashion_mnist_model.keras'):
    """
    Wczytuje wytrenowany model z pliku
    
    Args:
        model_path: sciezka do pliku modelu
    
    Returns:
        model: wczytany model Keras
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model nie zostal znaleziony: {model_path}")
    
    print(f"Wczytywanie modelu z: {model_path}")
    model = keras.models.load_model(model_path)
    print("Model wczytany pomyslnie!")
    
    return model


def evaluate_model(model, x_test, y_test):
    """
    Ocenia model na zbiorze testowym
    
    Args:
        model: wytrenowany model
        x_test, y_test: dane testowe
    
    Returns:
        tuple: (test_loss, test_accuracy)
    """
    print("\nOcena modelu na zbiorze testowym...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=1)
    
    print(f"\nStrata testowa: {test_loss:.4f}")
    print(f"Dokladnosc testowa: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    return test_loss, test_accuracy


if __name__ == "__main__":
    # Ustawienie seed dla reprodukowalnosci
    np.random.seed(42)
    tf.random.set_seed(42)
    
    print("=" * 70)
    print("SYSTEM KLASYFIKACJI ODZIEZY - FASHION MNIST")
    print("=" * 70)
    
    # 1. Wczytanie danych
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()
    
    # 2. Przygotowanie danych
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = preprocess_data(
        x_train, y_train, x_test, y_test, validation_split=0.2
    )
    
    # 3. Utworzenie modelu
    model = create_deep_cnn_model(input_shape=(28, 28, 1), num_classes=10)
    
    # 4. Trening modelu
    history = train_model(
        model, x_train, y_train, x_val, y_val,
        epochs=50,
        batch_size=64
    )
    
    # 5. Ocena modelu
    test_loss, test_accuracy = evaluate_model(model, x_test, y_test)
    
    print("\n" + "=" * 70)
    print("TRENING ZAKONCZONY POMYSLNIE!")
    print(f"Koncowa dokladnosc na zbiorze testowym: {test_accuracy*100:.2f}%")
    print("=" * 70)
