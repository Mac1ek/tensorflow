# Fashion-MNIST - System Klasyfikacji Odziezy

Kompletny system do klasyfikacji obrazow odziezy bez polskich znakow.

## SZYBKI START

### 1. Naprawa TensorFlow (WYMAGANE!)
**Przeczytaj:** `INSTALL_FIX.md`

Krotko:
```powershell
# PowerShell jako Administrator
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force

# Zrestartuj terminal, potem:
pip install tensorflow
```

### 2. Test podstawowy
```bash
python test_basic.py
```

### 3. Trening modelu
```bash
python main.py train --epochs 50 --batch-size 64
```

### 4. Test ze zdjeciem
**Przeczytaj:** `JAK_TESTOWAC_ZDJECIA.md`

Krotko:
```bash
# Test z losowym obrazem Fashion-MNIST
python test_image.py

# Test z wlasnym zdjeciem
python test_image.py mojobraz.png

# Utworz przykladowe obrazy
python test_image.py --create-samples
```

## Pliki projektu

### Moduly glowne (BEZ polskich znakow!):
- `fashion_model.py` - Glowny modul CNN (byl tensorflow.py)
- `visualization.py` - Wizualizacje
- `evaluation.py` - Metryki (precision, recall, F1)
- `prediction.py` - Predykcje na obrazach
- `main.py` - Punkt wejscia aplikacji

### Testy:
- `test_basic.py` - Test podstawowej funkcjonalnosci
- `test_image.py` - Test predykcji na zdjeciach

### Dokumentacja:
- `INSTALL_FIX.md` - Naprawa TensorFlow (PRZECZYTAJ NAJPIERW!)
- `JAK_TESTOWAC_ZDJECIA.md` - Jak testowac ze zdjeciami
- `USAGE.md` - Pelna dokumentacja (z polskimi znakami)
- `Readme.md` - Opis projektu (z polskimi znakami)

## Struktura katalogow

```
D:\Projects\tensorflow\
├── fashion_model.py        # Glowny modul (PRZEMIANOWANY!)
├── visualization.py        # Wizualizacje
├── evaluation.py          # Ocena modelu
├── prediction.py          # Predykcje
├── main.py               # Aplikacja glowna
├── test_basic.py         # Testy podstawowe
├── test_image.py         # Testy ze zdjeciami
├── requirements.txt      # Zaleznosci
├── INSTALL_FIX.md       # INSTRUKCJA NAPRAWY
├── JAK_TESTOWAC_ZDJECIA.md  # INSTRUKCJA TESTOW
├── models/              # Modele (tworzone po treningu)
├── visualizations/      # Wykresy (tworzone automatycznie)
├── results/            # Raporty (tworzone automatycznie)
└── sample_images/      # Przykladowe obrazy (po --create-samples)
```

## Architektura CNN

5 blokow konwolucyjnych:
- Blok 1: Conv2D(32) x2 + BatchNorm + MaxPool + Dropout
- Blok 2: Conv2D(64) x2 + BatchNorm + MaxPool + Dropout
- Blok 3: Conv2D(128) x2 + BatchNorm + MaxPool + Dropout
- Blok 4: Conv2D(256) + BatchNorm + Dropout
- Blok 5: Conv2D(512) + BatchNorm + Dropout
- FC: Dense(512) + Dense(256) + Dense(10)

Parametry: ~2.5M, Dokladnosc: 93-95%

## 10 klas odziezy

0. T-shirt/top
1. Spodnie
2. Pulower
3. Sukienka
4. Plaszcz
5. Sandal
6. Koszula
7. Sneaker
8. Torba
9. Botki

## Wazne zmiany

1. **tensorflow.py → fashion_model.py** (unikniecie kolizji nazw!)
2. **Wszystkie polskie znaki usuniete** (a,c,e,l,n,o,s,z)
3. **Python 3.13 wymaga TensorFlow 2.20.0**

## Pomoc

Problem z TensorFlow? → `INSTALL_FIX.md`
Jak testowac zdjecia? → `JAK_TESTOWAC_ZDJECIA.md`
Pelna dokumentacja? → `USAGE.md`

---
Projekt bez polskich znakow | TensorFlow 2.20.0 | Python 3.13
