"""
Glowny plik aplikacji do klasyfikacji odziezy Fashion-MNIST
Integruje wszystkie moduly: trening, wizualizacje, ocene i predykcje
"""

import os
import argparse
import numpy as np

import fashion_model as tf_module
import visualization as viz
import evaluation as eval_module
import prediction as pred


def setup_directories():
    """Tworzy niezbedne katalogi"""
    for directory in ['models', 'visualizations', 'results']:
        os.makedirs(directory, exist_ok=True)


def train_mode(epochs=50, batch_size=64):
    """Tryb treningu modelu"""
    print("\n" + "="*70)
    print("TRYB TRENINGU - FASHION MNIST")
    print("="*70)
    
    # Wczytanie danych
    (x_train, y_train), (x_test, y_test) = tf_module.load_fashion_mnist()
    
    # Przygotowanie danych
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = tf_module.preprocess_data(
        x_train, y_train, x_test, y_test, validation_split=0.2
    )
    
    # Utworzenie modelu
    model = tf_module.create_deep_cnn_model(input_shape=(28, 28, 1), num_classes=10)
    
    # Trening modelu
    history = tf_module.train_model(
        model, x_train, y_train, x_val, y_val,
        epochs=epochs,
        batch_size=batch_size
    )
    
    # Wizualizacja
    viz.plot_training_history(history)
    
    # Ocena
    test_loss, test_accuracy = tf_module.evaluate_model(model, x_test, y_test)
    
    print(f"\nKoncowa dokladnosc: {test_accuracy*100:.2f}%")


def evaluate_mode():
    """Tryb ewaluacji modelu"""
    print("\n" + "="*70)
    print("TRYB EWALUACJI")
    print("="*70)
    
    model = tf_module.load_trained_model()
    (_, _), (x_test, y_test) = tf_module.load_fashion_mnist()
    
    x_test = x_test.astype('float32') / 255.0
    x_test = np.expand_dims(x_test, axis=-1)
    
    metrics = eval_module.calculate_detailed_metrics(model, x_test, y_test)
    eval_module.plot_confusion_matrix(y_test, metrics['predictions'])


if __name__ == "__main__":
    setup_directories()
    
    parser = argparse.ArgumentParser(description='Fashion-MNIST Classification System')
    parser.add_argument('mode', choices=['train', 'evaluate'], help='Operation mode')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_mode(epochs=args.epochs, batch_size=args.batch_size)
    elif args.mode == 'evaluate':
        evaluate_mode()


print("Modul glowny zaladowany")
