"""
Preprocesamiento de datos para clasificación de sentimientos.
Carga el dataset, limpia texto y divide en train/test.
"""

import pandas as pd
import numpy as np
import re
import pickle
from sklearn.model_selection import train_test_split


def load_data(filepath: str) -> pd.DataFrame:
    """Carga el dataset desde CSV."""
    df = pd.read_csv(filepath)
    print(f"Dataset cargado: {len(df)} registros")
    print(f"Columnas: {df.columns.tolist()}")
    print(f"Distribución de clases:\n{df['sentiments'].value_counts()}")
    return df


def clean_text(text: str) -> str:
    """Limpia el texto: minúsculas, elimina caracteres especiales, etc."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    # Eliminar URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    # Eliminar caracteres especiales pero mantener espacios
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Eliminar espacios múltiples
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica limpieza y preprocesamiento al DataFrame."""
    df = df.copy()
    df['cleaned_review'] = df['cleaned_review'].apply(clean_text)
    # Eliminar filas con texto vacío
    df = df[df['cleaned_review'].str.len() > 0]
    print(f"Después de limpieza: {len(df)} registros")
    return df


def encode_labels(df: pd.DataFrame):
    """Codifica las etiquetas: positive=2, neutral=1, negative=0."""
    label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
    inverse_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
    df['label'] = df['sentiments'].map(label_map)
    return df, inverse_map


def split_data(X, y, test_size=0.2, random_state=42):
    """Divide los datos en train y test."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def save_processed_data(X_train, X_test, y_train, y_test, output_dir: str):
    """Guarda los datos procesados en disco."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    data = {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test
    }
    with open(os.path.join(output_dir, 'split_data.pkl'), 'wb') as f:
        pickle.dump(data, f)
    print(f"Datos guardados en {output_dir}/split_data.pkl")


def run_preprocessing():
    """Pipeline principal de preprocesamiento."""
    # Rutas
    raw_path = 'data/raw/amazon_reviews.csv'
    processed_dir = 'data/processed'

    # 1. Cargar
    df = load_data(raw_path)

    # 2. Limpiar
    df = preprocess_data(df)

    # 3. Codificar etiquetas
    df, inverse_map = encode_labels(df)
    print(f"\nMapeo de etiquetas: {inverse_map}")

    # 4. Retornar para siguiente etapa (feature engineering)
    return df, inverse_map


if __name__ == "__main__":
    df, label_map = run_preprocessing()
    print("\nPreprocesamiento completado.")
    print(df.head())
