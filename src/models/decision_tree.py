"""
Modelo de Árbol de Decisión para clasificación de sentimientos.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os


class SentimentDecisionTree:
    """Clasificador de sentimientos usando Decision Tree."""

    def __init__(self, max_depth=10, min_samples_split=5, min_samples_leaf=2, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.model = None
        self.class_names = ['negative', 'neutral', 'positive']

    def fit(self, X_train, y_train):
        """Entrena el modelo Decision Tree."""
        self.model = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            class_weight='balanced'  # Manejar desbalance de clases
        )
        self.model.fit(X_train, y_train)
        print(f"Decision Tree entrenado.")
        print(f"  Profundidad máxima: {self.max_depth}")
        print(f"  Número de nodos hoja: {self.model.get_n_leaves()}")
        print(f"  Profundidad real: {self.model.get_depth()}")
        return self

    def predict(self, X):
        """Predice las etiquetas para X."""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Retorna probabilidades de pertenencia a cada clase."""
        return self.model.predict_proba(X)

    def evaluate(self, X_test, y_test):
        """Evalúa el modelo y retorna métricas."""
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        report = classification_report(
            y_test, y_pred,
            target_names=self.class_names,
            output_dict=True
        )

        print(f"\n=== Decision Tree Results ===")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=self.class_names))

        return {
            'accuracy': accuracy,
            'report': report,
            'y_pred': y_pred
        }

    def save(self, filepath: str):
        """Guarda el modelo entrenado."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Modelo guardado en {filepath}")

    def load(self, filepath: str):
        """Carga un modelo desde disco."""
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        return self


def run_decision_tree(X_train, X_test, y_train, y_test, output_dir='models'):
    """Entrena y evalúa el modelo Decision Tree."""
    model = SentimentDecisionTree(max_depth=15, random_state=42)
    model.fit(X_train, y_train)
    results = model.evaluate(X_test, y_test)
    model.save(os.path.join(output_dir, 'decision_tree_model.pkl'))
    return model, results


if __name__ == "__main__":
    # Test básico
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=100, n_features=20, n_classes=3, random_state=42)
    model = SentimentDecisionTree(max_depth=5)
    model.fit(X, y)
    print(f"Test básico - Predicciones: {model.predict(X[:5])}")
