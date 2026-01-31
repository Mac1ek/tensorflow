"""
Modul do wizualizacji danych i wynikow dla Fashion-MNIST
Zawiera funkcje do wyswietlania obrazow, krzywych treningu i rozkladu klas
"""

import matplotlib.pyplot as plt
import numpy as np
import fashion_model
CLASS_NAMES = fashion_model.CLASS_NAMES
import seaborn as sns


def plot_sample_images(x_data, y_data, num_samples=25, title="Przykladowe obrazy"):
    """Wyswietla przykladowe obrazy z ich etykietami"""
    indices = np.random.choice(len(x_data), num_samples, replace=False)
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    
    plt.figure(figsize=(15, 15))
    plt.suptitle(title, fontsize=16, fontweight='bold')
    
    for i, idx in enumerate(indices):
        plt.subplot(grid_size, grid_size, i + 1)
        if x_data[idx].shape[-1] == 1:
            plt.imshow(x_data[idx].squeeze(), cmap='gray')
        else:
            plt.imshow(x_data[idx])
        plt.title(f"{CLASS_NAMES[y_data[idx]]}", fontsize=10)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('visualizations/sample_images.png', dpi=150, bbox_inches='tight')
    print("Zapisano wizualizacje przykladowych obrazow: visualizations/sample_images.png")
    plt.show()


def plot_training_history(history, save_path='visualizations/training_history.png'):
    """Wyswietla krzywe dokladnosci i straty podczas treningu"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle('Historia treningu modelu', fontsize=16, fontweight='bold')
    
    axes[0].plot(history.history['accuracy'], label='Dokladnosc treningowa', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Dokladnosc walidacyjna', linewidth=2)
    axes[0].set_xlabel('Epoka', fontsize=12)
    axes[0].set_ylabel('Dokladnosc', fontsize=12)
    axes[0].set_title('Dokladnosc modelu', fontsize=14)
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history.history['loss'], label='Strata treningowa', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Strata walidacyjna', linewidth=2)
    axes[1].set_xlabel('Epoka', fontsize=12)
    axes[1].set_ylabel('Strata', fontsize=12)
    axes[1].set_title('Strata modelu', fontsize=14)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Zapisano historie treningu: {save_path}")
    plt.show()


print("Modul wizualizacji zaladowany")
