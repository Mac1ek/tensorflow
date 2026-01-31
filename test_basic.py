"""
Szybki test podstawowej funkcjonalnosci systemu
Uruchom: python test_basic.py
"""

import sys
import os

print("="*70)
print("TEST PODSTAWOWEJ FUNKCJONALNOSCI")
print("="*70)

# Test 1: Import modulow
print("\n1. Test importow modulow...")
try:
    import fashion_model as tf_module
    import visualization as viz
    import evaluation as eval_module
    import prediction as pred
    print("   Wszystkie moduly zaimportowane poprawnie")
except Exception as e:
    print(f"   Blad importu: {e}")
    sys.exit(1)

# Test 2: Sprawdzenie TensorFlow
print("\n2. Test TensorFlow...")
try:
    import tensorflow as tf
    print(f"   TensorFlow wersja: {tf.__version__}")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"   Dostepne GPU: {len(gpus)}")
    else:
        print("   GPU niedostepne (trening na CPU)")
except Exception as e:
    print(f"   Blad TensorFlow: {e}")
    sys.exit(1)

# Test 3: Sprawdzenie struktury katalogow
print("\n3. Test struktury projektu...")
try:
    files = ['fashion_model.py', 'visualization.py', 'evaluation.py', 
             'prediction.py', 'main.py', 'requirements.txt']
    for file in files:
        if os.path.exists(file):
            print(f"   {file}")
        else:
            print(f"   Brak pliku: {file}")
except Exception as e:
    print(f"   Blad: {e}")

# Test 4: Test wczytania danych (maly test)
print("\n4. Test wczytania Fashion-MNIST...")
try:
    (x_train, y_train), (x_test, y_test) = tf_module.load_fashion_mnist()
    print(f"   Dane wczytane: train={x_train.shape}, test={x_test.shape}")
    print(f"   Klasy: {len(tf_module.CLASS_NAMES)}")
except Exception as e:
    print(f"   Blad wczytywania danych: {e}")
    sys.exit(1)

# Test 5: Test preprocessingu
print("\n5. Test preprocessingu danych...")
try:
    # Uzyj tylko malej probki
    x_train_small = x_train[:1000]
    y_train_small = y_train[:1000]
    x_test_small = x_test[:100]
    y_test_small = y_test[:100]
    
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = tf_module.preprocess_data(
        x_train_small, y_train_small, x_test_small, y_test_small, validation_split=0.2
    )
    print(f"   Preprocessing OK: train={x_tr.shape}, val={x_val.shape}, test={x_te.shape}")
except Exception as e:
    print(f"   Blad preprocessingu: {e}")
    sys.exit(1)

# Test 6: Test utworzenia modelu
print("\n6. Test budowy modelu...")
try:
    model = tf_module.create_deep_cnn_model(input_shape=(28, 28, 1), num_classes=10)
    print(f"   Model utworzony pomyslnie")
    print(f"   Liczba parametrow: {model.count_params():,}")
except Exception as e:
    print(f"   Blad budowy modelu: {e}")
    sys.exit(1)

# Test 7: Utworzenie katalogow
print("\n7. Test tworzenia katalogow...")
try:
    os.makedirs('models', exist_ok=True)
    os.makedirs('visualizations', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    print("   Katalogi utworzone: models/, visualizations/, results/")
except Exception as e:
    print(f"   Blad tworzenia katalogow: {e}")

print("\n" + "="*70)
print("WSZYSTKIE TESTY PODSTAWOWE ZAKONCZONE POMYSLNIE!")
print("="*70)
print("\nSystem jest gotowy do uzycia!")
print("\nAby wytrenowac model, uruchom:")
print("  python main.py train --epochs 50 --batch-size 64")
print("\nAby zobaczyc wszystkie opcje:")
print("  python main.py --help")
print("="*70)
