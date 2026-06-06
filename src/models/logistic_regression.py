"""
Modelo de Regresión Logística para clasificación de sentimientos.
Útil para clasificación multiclase con probabilidades.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os


class SentimentLogisticRegression:
    """Clasificador de sentimientos usando Regresión Logística."""

    def __init__(self, max_iter=1000, random_state=42, C=1.0, solver='lbfgs'):
        self.max_iter = max_iter
        self.random_state = random_state
        self.C = C  # Parámetro de regularización (inverso)
        self.solver = solver
        self.model = None
        self.class_names = ['negative', 'neutral', 'positive']

    def fit(self, X_train, y_train):
        """Entrena el modelo de Regresión Logística."""
        self.model = LogisticRegression(
            max_iter=self.max_iter,
            random_state=self.random_state,
            C=self.C,
            solver=self.solver,
            class_weight='balanced',
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        print(f"Regresión Logística entrenada.")
        print(f"  Solver: {self.solver}")
        print(f"  Regularización C: {self.C}")
        print(f"  Número de iteraciones: {self.model.n_iter_[0]}")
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

        print(f"\n=== Logistic Regression Results ===")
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


def run_logistic_regression(X_train, X_test, y_train, y_test, output_dir='models'):
    """Entrena y evalúa el modelo de Regresión Logística."""
    model = SentimentLogisticRegression(max_iter=1000, C=1.0)
    model.fit(X_train, y_train)
    results = model.evaluate(X_test, y_test)
    model.save(os.path.join(output_dir, 'logistic_regression_model.pkl'))
    return model, results


if __name__ == "__main__":
    # Test básico
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=100, n_features=20, n_classes=3, random_state=42)
    model = SentimentLogisticRegression()
    model.fit(X, y)
    print(f"Test básico - Predicciones: {model.predict(X[:5])}")
