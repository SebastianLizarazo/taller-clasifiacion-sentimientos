"""
Módulo de evaluación: Matriz de Confusión y Curvas ROC-AUC.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import os


def plot_confusion_matrix(y_true, y_pred, class_names, title='Matriz de Confusión', save_path=None):
    """
    Genera y guarda la matriz de confusión como imagen.

    Args:
        y_true: Etiquetas reales
        y_pred: Predicciones del modelo
        class_names: Nombres de las clases ['negative', 'neutral', 'positive']
        title: Título del gráfico
        save_path: Ruta para guardar la imagen
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('Etiqueta Real')
    plt.xlabel('Etiqueta Predicha')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Matriz de confusión guardada en {save_path}")
    plt.close()

    return cm


def compute_roc_auc(y_true, y_proba, class_names, title='Curva ROC', save_path=None):
    """
    Calcula y grafica las curvas ROC para cada clase (One-vs-Rest).
    Retorna el AUC promedio.

    Args:
        y_true: Etiquetas reales (ONE-HOT o codificadas)
        y_proba: Probabilidades predichas [n_samples, n_classes]
        class_names: Nombres de las clases
        title: Título del gráfico
        save_path: Ruta para guardar

    Returns:
        mean_auc: AUC promedio ponderado
        auc_per_class: AUC por clase
    """
    n_classes = len(class_names)

    # Convertir y_true a one-hot si es necesario
    if len(y_true.shape) == 1 or y_true.shape[1] == 1:
        y_true_onehot = np.zeros((len(y_true), n_classes))
        for i, label in enumerate(y_true):
            y_true_onehot[i, label] = 1
    else:
        y_true_onehot = y_true

    fpr = {}
    tpr = {}
    auc_class = {}

    plt.figure(figsize=(10, 8))

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_onehot[:, i], y_proba[:, i])
        auc_class[i] = auc(fpr[i], tpr[i])
        plt.plot(fpr[i], tpr[i], label=f'{class_names[i]} (AUC = {auc_class[i]:.3f})')

    # Calcular AUC macro y weighted
    mean_auc = np.mean(list(auc_class.values()))
    auc_values = list(auc_class.values())

    # AUC weighted porsupport
    plt.plot([0, 1], [0, 1], 'k--', label='Línea base (AUC = 0.500)')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tasa de Falsos Positivos (FPR)')
    plt.ylabel('Tasa de Verdaderos Positivos (TPR)')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Curva ROC guardada en {save_path}")
    plt.close()

    return mean_auc, auc_class


def evaluate_model(model, X_test, y_test, model_name, class_names, output_dir='reports/figures'):
    """
    Evalúa un modelo completo: matriz de confusión + ROC-AUC.

    Args:
        model: Modelo con métodos predict() y predict_proba()
        X_test: Datos de test
        y_test: Etiquetas reales
        model_name: Nombre del modelo para los gráficos
        class_names: Nombres de las clases
        output_dir: Directorio para guardar gráficos

    Returns:
        dict con métricas
    """
    # Predicciones
    y_pred = model.predict(X_test)

    # Manejar modelos sin predict_proba (como OneR)
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)
    else:
        # Crear probabilidades uniformes para OneR
        n_classes = len(class_names)
        y_proba = np.zeros((len(y_pred), n_classes))
        for i, pred in enumerate(y_pred):
            y_proba[i, pred] = 1.0

    # Métricas básicas
    metrics = {
        'model': model_name,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision_macro': precision_score(y_test, y_pred, average='macro'),
        'recall_macro': recall_score(y_test, y_pred, average='macro'),
        'f1_macro': f1_score(y_test, y_pred, average='macro'),
        'precision_weighted': precision_score(y_test, y_pred, average='weighted'),
        'recall_weighted': recall_score(y_test, y_pred, average='weighted'),
        'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
    }

    # Matriz de confusión
    cm_path = os.path.join(output_dir, f'{model_name}_confusion_matrix.png')
    cm = plot_confusion_matrix(y_test, y_pred, class_names,
                                title=f'Matriz de Confusión - {model_name}',
                                save_path=cm_path)
    metrics['confusion_matrix'] = cm

    # ROC-AUC
    roc_path = os.path.join(output_dir, f'{model_name}_roc_curve.png')
    mean_auc, auc_per_class = compute_roc_auc(
        y_test, y_proba, class_names,
        title=f'Curva ROC - {model_name}',
        save_path=roc_path
    )
    metrics['mean_auc'] = mean_auc
    metrics['auc_per_class'] = auc_per_class

    return metrics


def compare_models(results_list, save_path='reports/figures/model_comparison.png'):
    """
    Compara múltiples modelos en una tabla y gráfico comparativo.

    Args:
        results_list: Lista de dicts con métricas de cada modelo
        save_path: Ruta para guardar el gráfico
    """
    # Crear DataFrame con métricas
    df_metrics = pd.DataFrame(results_list)

    # Tabla comparativa
    print("\n" + "="*80)
    print("COMPARACIÓN DE MODELOS")
    print("="*80)

    comparison_df = df_metrics[['model', 'accuracy', 'precision_weighted',
                                  'recall_weighted', 'f1_weighted', 'mean_auc']].copy()
    comparison_df.columns = ['Modelo', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    print(comparison_df.to_string(index=False))

    # Determinar mejor modelo
    best_model_idx = df_metrics['mean_auc'].idxmax()
    best_model = df_metrics.loc[best_model_idx, 'model']
    print(f"\nMEJOR MODELO (por AUC-ROC): {best_model}")

    # Gráfico comparativo
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Gráfico de barras para métricas
    metrics_to_plot = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
    x = np.arange(len(df_metrics))
    width = 0.2

    for i, metric in enumerate(metrics_to_plot):
        axes[0].bar(x + i*width, df_metrics[metric], width, label=metric.replace('_', ' ').title())

    axes[0].set_xlabel('Modelo')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Comparación de Métricas')
    axes[0].set_xticks(x + width * 1.5)
    axes[0].set_xticklabels(df_metrics['model'], rotation=15)
    axes[0].legend()
    axes[0].set_ylim([0, 1])
    axes[0].grid(True, alpha=0.3)

    # Gráfico de AUC-ROC
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars = axes[1].bar(df_metrics['model'], df_metrics['mean_auc'], color=colors)
    axes[1].set_xlabel('Modelo')
    axes[1].set_ylabel('AUC-ROC')
    axes[1].set_title('Comparación AUC-ROC')
    axes[1].set_ylim([0, 1])
    axes[1].grid(True, alpha=0.3)

    # Highlight mejor
    for bar, auc_val in zip(bars, df_metrics['mean_auc']):
        if auc_val == df_metrics['mean_auc'].max():
            bar.set_edgecolor('gold')
            bar.set_linewidth(3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nGráfico comparativo guardado en {save_path}")
    plt.close()

    return comparison_df


def save_metrics_to_csv(results_list, save_path='reports/metrics/comparison.csv'):
    """Guarda las métricas en CSV para el informe."""
    df = pd.DataFrame(results_list)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Métricas guardadas en {save_path}")


if __name__ == "__main__":
    # Test básico
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    X, y = make_classification(n_samples=200, n_features=20, n_classes=3, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    results = evaluate_model(model, X_test, y_test, 'Test_Model', ['neg', 'neu', 'pos'])
    print(f"\nResultados: {results}")
