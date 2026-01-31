# INSTRUKCJA - JAK TESTOWAC ZE ZDJECIEM

## Krok po kroku

### 1. Najpierw wytrenuj model (jesli jeszcze nie masz)

```bash
python main.py train --epochs 50 --batch-size 64
```

To stworzy plik: `models/fashion_mnist_model.keras`

### 2. Testowanie ze zdjeciem - 3 sposoby

#### Sposob 1: Test z losowym obrazem Fashion-MNIST
```bash
python test_image.py
# Wybierz opcje: 1
```

#### Sposob 2: Test z wlasnym obrazem
```bash
python test_image.py mojobraz.png
```

Lub interaktywnie:
```bash
python test_image.py
# Wybierz opcje: 2
# Podaj sciezke do obrazu
```

#### Sposob 3: Utworz przykladowe obrazy i testuj
```bash
# Utworz przykladowe obrazy
python test_image.py --create-samples

# Teraz testuj przykladowe obrazy
python test_image.py sample_images/Spodnie_sample_1.png
python test_image.py sample_images/Koszula_sample_2.png
```

### 3. Wymagania dla wlasnego obrazu

Twoje zdjecie powinno byc:
- Format: PNG, JPG, lub BMP
- Najlepiej: ciemny obiekt na jasnym tle (lub odwrotnie)
- Rozmiar: dowolny (zostanie zmieniony na 28x28)
- Obiekt: element odziezy (koszula, spodnie, but, etc.)

### 4. Przykladowe uzycie programatyczne

```python
import fashion_model as tf_module
import prediction as pred

# Wczytaj model
model = tf_module.load_trained_model('models/fashion_mnist_model.keras')

# Predykcja dla obrazu
klasa, pewnosc, prawdopodobienstwa = pred.predict_single_image(
    model, 
    'mojobraz.png',
    show_visualization=True  # Pokaze wykres
)

print(f"Przewidziana klasa: {tf_module.CLASS_NAMES[klasa]}")
print(f"Pewnosc: {pewnosc*100:.2f}%")
```

### 5. Przyklady komend

```bash
# Test z Fashion-MNIST
python test_image.py

# Test z wlasnym zdjeciem
python test_image.py C:\Users\Username\Pictures\koszula.jpg

# Utworz przykladowe obrazy
python test_image.py --create-samples

# Test przykladowego obrazu
python test_image.py sample_images/T-shirt-top_sample_1.png
```

### 6. Struktura po utworzeniu przykladow

```
D:\Projects\tensorflow\
├── sample_images/           # Przykladowe obrazy do testow
│   ├── T-shirt-top_sample_1.png
│   ├── T-shirt-top_sample_2.png
│   ├── Spodnie_sample_1.png
│   ├── Spodnie_sample_2.png
│   └── ... (20 plikow)
├── test_image.png          # Ostatnio testowany obraz
└── ...
```

### 7. Co robi skrypt test_image.py?

1. **Wczytuje model** z `models/fashion_mnist_model.keras`
2. **Przygotowuje obraz**:
   - Konwertuje do skali szarosci
   - Zmienia rozmiar na 28x28
   - Normalizuje wartosci pikseli
   - Odwraca kolory jesli potrzeba
3. **Wykonuje predykcje**
4. **Pokazuje wyniki**:
   - Przewidziana klasa
   - Pewnosc predykcji
   - Top 3-5 najbardziej prawdopodobnych klas

### 8. Rozwiazywanie problemow

#### Problem: "Model nie istnieje"
```bash
# Rozwiazanie: Wytrenuj model
python main.py train --epochs 50
```

#### Problem: "Plik nie istnieje"
```bash
# Sprawdz sciezke:
python -c "import os; print(os.path.abspath('twojobraz.png'))"
```

#### Problem: Slaba predykcja
- Model Fashion-MNIST jest trenowany na 28x28 obrazach w skali szarosci
- Najlepiej dzialaja proste, wyrazne obrazy odziezy
- Sprobuj roznymi obrazami z sample_images/

### 9. Dodatkowe opcje

Edytuj `test_image.py` aby dostosowac:
- `show_visualization=True` - pokaze wykres z prawdopodobienstwami
- Zmien ilosc Top-K predykcji
- Dodaj zapisywanie wynikow do pliku

---

## Szybki start

```bash
# 1. Utworz przykladowe obrazy
python test_image.py --create-samples

# 2. Testuj pierwszy obraz
python test_image.py sample_images/Spodnie_sample_1.png

# 3. Testuj swoj obraz
python test_image.py mojobraz.jpg
```

To wszystko! :)
