"""
Modelo OneR (One Rule) para clasificación de sentimientos.
OneR genera una sola regla basada en el feature más predictivo.
"""

import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os


class OneRClassifier:
    """
    Clasificador OneR: genera UNA regla por cada feature y selecciona
    la mejor (la que minimiza el error de clasificación).

    Ejemplo de regla: "Si la palabra 'love' aparece → positive"
    """

    def __init__(self):
        self.best_feature_index = None
        self.best_feature_name = None
        self.rules = {}  # {feature_value: class_label}
        self.default_rule = None
        self.model = None

    def _generate_rules_for_feature(self, X, y, feature_index):
        """Genera reglas para un feature específico."""
        rules = {}
        feature_values = X[:, feature_index]

        # Para cada valor único del feature
        unique_vals = np.unique(feature_values)
        for val in unique_vals:
            # Qué clase predomina cuando este feature = val?
            mask = feature_values == val
            if np.sum(mask) > 0:
                classes_at_val = y[mask]
                most_common = Counter(classes_at_val).most_common(1)[0][0]
                rules[val] = most_common

        # Calcular error de estas reglas
        predictions = np.array([rules.get(v, self.default_rule) for v in feature_values])
        error = np.sum(predictions != y) / len(y)

        return rules, error

    def fit(self, X, y):
        """
        Entrena OneR: encuentra el feature que produce menor error.

        Para features continuos (TF-IDF), los discretiza en bins.
        """
        n_samples, n_features = X.shape

        # Convertir a array si es necesario
        if hasattr(X, 'toarray'):
            X = X.toarray()

        # Hallar la clase por defecto (la más frecuente)
        self.default_rule = Counter(y).most_common(1)[0][0]

        best_error = float('inf')
        best_rules = None
        best_feature = None

        # Evaluar cada feature
        for feature_idx in range(min(n_features, 1000)):  # Limitar a 1000 features por performance
            feature_values = X[:, feature_idx]

            # Para TF-IDF: discretizar en quantile bins
            try:
                bins = pd.qcut(feature_values, q=10, duplicates='drop')
                bins = bins.codes
            except:
                bins = np.digitize(feature_values, np.percentile(feature_values, [10, 20, 30, 40, 50, 60, 70, 80, 90]))

            rules = {}
            for bin_val in np.unique(bins):
                mask = bins == bin_val
                if np.sum(mask) > 0:
                    classes_at_bin = y[mask]
                    most_common = Counter(classes_at_bin).most_common(1)[0][0]
                    rules[bin_val] = most_common

            # Calcular error
            predictions = np.array([rules.get(b, self.default_rule) for b in bins])
            error = np.sum(predictions != y) / len(y)

            if error < best_error:
                best_error = error
                best_rules = rules
                best_feature = feature_idx

        self.best_feature_index = best_feature
        self.rules = best_rules
        self.model = 'OneR'

        print(f"OneR entrenado.")
        print(f"  Best feature index: {self.best_feature_index}")
        print(f"  Número de reglas: {len(self.rules)}")
        print(f"  Error de entrenamiento: {best_error:.4f}")

        return self

    def predict(self, X):
        """Predice usando la regla aprendida."""
        if hasattr(X, 'toarray'):
            X = X.toarray()

        predictions = []
        for row in X:
            feature_val = row[self.best_feature_index]
            # Discretizar el valor
            try:
                bins = pd.qcut(np.array([feature_val]), q=10, duplicates='drop')
                bin_val = bins.codes[0]
            except:
                bin_val = np.digitize(np.array([feature_val]), np.percentile(X[:, self.best_feature_index], [10, 20, 30, 40, 50, 60, 70, 80, 90]))[0]

            pred = self.rules.get(bin_val, self.default_rule)
            predictions.append(pred)

        return np.array(predictions)

    def evaluate(self, X_test, y_test):
        """Evalúa el modelo y retorna métricas."""
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        report = classification_report(
            y_test, y_pred,
            target_names=['negative', 'neutral', 'positive'],
            output_dict=True
        )

        print(f"\n=== OneR Results ===")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['negative', 'neutral', 'positive']))

        return {
            'accuracy': accuracy,
            'report': report,
            'y_pred': y_pred
        }

    def save(self, filepath: str):
        """Guarda el modelo."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        model_data = {
            'best_feature_index': self.best_feature_index,
            'rules': self.rules,
            'default_rule': self.default_rule
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Modelo guardado en {filepath}")


def run_oner(X_train, X_test, y_train, y_test, output_dir='models'):
    """Entrena y evalúa el modelo OneR."""
    model = OneRClassifier()
    model.fit(X_train, y_train)
    results = model.evaluate(X_test, y_test)
    model.save(os.path.join(output_dir, 'oner_model.pkl'))
    return model, results


if __name__ == "__main__":
    # Test básico
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=100, n_features=5, n_classes=3, random_state=42)
    model = OneRClassifier()
    model.fit(X, y)
    print(f"Test básico - Predicciones: {model.predict(X[:5])}")
