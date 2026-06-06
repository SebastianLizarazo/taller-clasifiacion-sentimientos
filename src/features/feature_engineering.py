"""
Feature Engineering usando TF-IDF para convertir texto a vectores numéricos.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import os


def create_tfidf_features(X_train_text, X_test_text, max_features=5000, min_df=2):
    """
    Crea features TF-IDF a partir del texto.

    Args:
        X_train_text: Series o lista de textos de entrenamiento
        X_test_text: Series o lista de textos de test
        max_features: Máximo número de features (vocabulario)
        min_df: Frecuencia mínima de documento para incluir palabra

    Returns:
        X_train_tfidf, X_test_tfidf: Matrices sparse TF-IDF
        vectorizer: El vectorizador entrenado (para usar en producción)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=0.95,  # Eliminar palabras que aparecen en >95% de docs
        ngram_range=(1, 2),  # Unigrams y bigrams
        stop_words='english'
    )

    # Entrenar Y transformar train
    X_train_tfidf = vectorizer.fit_transform(X_train_text)

    # Solo transformar test (usar vocabulario del train)
    X_test_tfidf = vectorizer.transform(X_test_text)

    print(f"Features TF-IDF: {X_train_tfidf.shape[1]} términos")
    print(f"Train shape: {X_train_tfidf.shape}")
    print(f"Test shape: {X_test_tfidf.shape}")

    # Mostrar algunas features más importantes
    feature_names = vectorizer.get_feature_names_out()
    print(f"\nPrimeras 20 features: {feature_names[:20].tolist()}")

    return X_train_tfidf, X_test_tfidf, vectorizer


def save_vectorizer(vectorizer, filepath: str):
    """Guarda el vectorizador para uso futuro."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Vectorizer guardado en {filepath}")


def load_vectorizer(filepath: str):
    """Carga el vectorizador desde disco."""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def run_feature_engineering(X_train_text, X_test_text, output_dir='data/processed'):
    """Pipeline de feature engineering."""
    # Crear features TF-IDF
    X_train_tfidf, X_test_tfidf, vectorizer = create_tfidf_features(
        X_train_text, X_test_text
    )

    # Guardar vectorizer
    save_vectorizer(vectorizer, os.path.join(output_dir, 'tfidf_vectorizer.pkl'))

    return X_train_tfidf, X_test_tfidf, vectorizer


if __name__ == "__main__":
    # Test básico
    sample_texts = [
        "I love this product it is amazing",
        "This is terrible hate it",
        "Okay product nothing special"
    ]
    vectorizer = TfidfVectorizer(max_features=100)
    X = vectorizer.fit_transform(sample_texts)
    print(f"Test TF-IDF shape: {X.shape}")
    print(f"Features: {vectorizer.get_feature_names_out()}")
