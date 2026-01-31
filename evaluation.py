"""
Modul do szczegolowej oceny modelu klasyfikacji Fashion-MNIST
Zawiera funkcje obliczania metryk: accuracy, precision, recall, F1-score
oraz macierz pomylek (confusion matrix)
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
import fashion_model
CLASS_NAMES = fashion_model.CLASS_NAMES


def calculate_detailed_metrics(model, x_test, y_test):
    """Oblicza szczegolowe metryki dla kazdej klasy"""
    print("\n" + "="*70)
    print("SZCZEGOLOWA OCENA MODELU")
    print("="*70)
    
    predictions = model.predict(x_test, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred, average=None)
    
    print(f"\nDokladnosc ogolna (Accuracy): {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("\nMETRYKI DLA POSZCZEGOLNYCH KLAS:")
    print("-"*70)
    print(f"{'Klasa':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-"*70)
    
    for i, class_name in enumerate(CLASS_NAMES):
        print(f"{class_name:<20} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f}")
    
    return {'accuracy': accuracy, 'predictions': y_pred}


def plot_confusion_matrix(y_true, y_pred, save_path='visualizations/confusion_matrix.png'):
    """Tworzy i wyswietla macierz pomylek"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Macierz pomylek (Confusion Matrix)', fontsize=16, fontweight='bold')
    plt.xlabel('Przewidziana klasa', fontsize=12)
    plt.ylabel('Prawdziwa klasa', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Macierz pomylek zapisana: {save_path}")
    plt.show()
    return cm


print("Modul ewaluacji zaladowany")
