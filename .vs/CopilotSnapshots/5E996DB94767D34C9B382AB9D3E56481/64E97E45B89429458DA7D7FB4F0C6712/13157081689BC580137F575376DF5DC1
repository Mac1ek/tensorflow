# WAZNIE - Instrukcja naprawy TensorFlow

## Problem
Blad: `No module named 'tensorflow.python'` 
Przyczyna: Niekompletna instalacja TensorFlow z powodu braku obslugi dlugich sciezek w Windows

## Rozwiazanie

### Opcja 1: Wlacz Long Path Support (ZALECANE)

1. Uruchom PowerShell jako **Administrator**
2. Wykonaj:
```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```
3. Uruchom ponownie terminal
4. Zainstaluj TensorFlow:
```powershell
pip install tensorflow
```

### Opcja 2: Uzyj Git Bash z krots zymi sciezkami

Lub zainstaluj w innym katalogu z krotsza sciezka.

### Opcja 3: Uzyw virtualenv w katalogu z krotsza sciezka

```bash
cd C:\
mkdir ml
cd ml
python -m venv venv
venv\Scripts\activate
pip install tensorflow numpy matplotlib scikit-learn seaborn pillow
```

## Po naprawie

Uruchom test:
```bash
python test_basic.py
```

## Stan projektu

WSZYSTKIE PLIKI SA JUZ BEZ POLSKICH ZNAKOW (OGONKOW):
- fashion_model.py (glowny modul - PRZEMIANOWANO z tensorflow.py aby uniknac kolizji!)
- visualization.py
- evaluation.py  
- prediction.py
- main.py
- test_basic.py

## Uzycie po naprawie TensorFlow

### Test podstawowy:
```bash
python test_basic.py
```

### Trening:
```bash
python main.py train --epochs 50 --batch-size 64
```

### Ewaluacja:
```bash
python main.py evaluate
```

### TEST ZE ZDJECIEM (zobacz JAK_TESTOWAC_ZDJECIA.md):
```bash
# Szybki test z losowym obrazem Fashion-MNIST
python test_image.py

# Test z wlasnym obrazem
python test_image.py mojobraz.png

# Utworz przykladowe obrazy
python test_image.py --create-samples
```

## Struktura projektu

```
D:\Projects\tensorflow\
├── fashion_model.py      # Glowny modul (byl tensorflow.py)
├── visualization.py      # Wizualizacje
├── evaluation.py         # Metryki i ocena
├── prediction.py         # Predykcje
├── main.py              # Punkt wejscia
├── test_basic.py        # Testy
├── requirements.txt     # Zaleznosci
├── models/             # Zapisane modele
├── visualizations/     # Wykresy
└── results/            # Raporty
```

## Uwagi

- Plik `tensorflow.py` byl PRZEMIANOWANY na `fashion_model.py` aby uniknac konfliktu z biblioteka TensorFlow
- Python 3.13 wymaga TensorFlow 2.20.0
- Wszystkie polskie znaki zostaly usuniete ze wszystkich plikow
