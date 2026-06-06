"""
Pipeline principal MLOps para Clasificación de Sentimientos.
Orquesta todos los componentes: preprocesamiento, features, modelos, evaluación.
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np

# Agregar src al path
sys.path.append(os.path.dirname(__file__))

from src.data.preprocessing import load_data, clean_text, preprocess_data, encode_labels, split_data
from src.features.feature_engineering import create_tfidf_features
from src.models.decision_tree import SentimentDecisionTree
from src.models.OneR import OneRClassifier
from src.models.logistic_regression import SentimentLogisticRegression
from src.evaluation.evaluation import evaluate_model, compare_models, save_metrics_to_csv


def run_pipeline():
    """Ejecuta el pipeline completo de MLOps."""

    print("="*80)
    print("PIPELINE MLOps - CLASIFICACIÓN DE SENTIMIENTOS")
    print("="*80)

    # ============================================
    # 1. DATA INGESTION
    # ============================================
    print("\n[1/6] DATA INGESTION")
    print("-"*40)

    raw_path = 'data/raw/amazon_reviews.csv'
    df = load_data(raw_path)

    # ============================================
    # 2. PREPROCESSING
    # ============================================
    print("\n[2/6] PREPROCESSING")
    print("-"*40)

    df = preprocess_data(df)
    df, label_map = encode_labels(df)

    # Extraer features y labels
    X_text = df['cleaned_review'].values
    y = df['label'].values

    # Train/test split
    X_train_text, X_test_text, y_train, y_test = split_data(X_text, y, test_size=0.2, random_state=42)

    print(f"\nDistribución en train:")
    unique, counts = np.unique(y_train, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  {label_map[u]}: {c} ({c/len(y_train)*100:.1f}%)")

    # ============================================
    # 3. FEATURE ENGINEERING
    # ============================================
    print("\n[3/6] FEATURE ENGINEERING (TF-IDF)")
    print("-"*40)

    X_train_tfidf, X_test_tfidf, vectorizer = create_tfidf_features(
        X_train_text, X_test_text,
        max_features=3000,  # Reducido para mejor performance
        min_df=2
    )

    print(f"TF-IDF features: {X_train_tfidf.shape[1]}")

    # ============================================
    # 4. MODEL TRAINING
    # ============================================
    print("\n[4/6] MODEL TRAINING")
    print("-"*40)

    class_names = ['negative', 'neutral', 'positive']

    # 4.1 Decision Tree
    print("\n--- Decision Tree ---")
    dt_model = SentimentDecisionTree(max_depth=15, random_state=42)
    dt_model.fit(X_train_tfidf, y_train)

    # 4.2 OneR
    print("\n--- OneR ---")
    oner_model = OneRClassifier()
    oner_model.fit(X_train_tfidf, y_train)

    # 4.3 Logistic Regression
    print("\n--- Logistic Regression ---")
    lr_model = SentimentLogisticRegression(max_iter=1000, C=1.0)
    lr_model.fit(X_train_tfidf, y_train)

    # ============================================
    # 5. EVALUATION
    # ============================================
    print("\n[5/6] EVALUATION")
    print("-"*40)

    output_dir = 'reports/figures'
    results_list = []

    # Evaluar Decision Tree
    print("\nEvaluando Decision Tree...")
    dt_results = evaluate_model(
        dt_model, X_test_tfidf, y_test,
        'Decision_Tree', class_names, output_dir
    )
    results_list.append(dt_results)

    # Evaluar OneR
    print("\nEvaluando OneR...")
    oner_results = evaluate_model(
        oner_model, X_test_tfidf, y_test,
        'OneR', class_names, output_dir
    )
    results_list.append(oner_results)

    # Evaluar Logistic Regression
    print("\nEvaluando Logistic Regression...")
    lr_results = evaluate_model(
        lr_model, X_test_tfidf, y_test,
        'Logistic_Regression', class_names, output_dir
    )
    results_list.append(lr_results)

    # ============================================
    # 6. MODEL COMPARISON
    # ============================================
    print("\n[6/6] MODEL COMPARISON")
    print("-"*40)

    comparison_df = compare_models(results_list)

    # Guardar métricas
    save_metrics_to_csv(results_list, 'reports/metrics/comparison.csv')

    # Guardar modelos
    os.makedirs('models', exist_ok=True)
    dt_model.save('models/decision_tree_model.pkl')
    oner_model.save('models/oner_model.pkl')
    lr_model.save('models/logistic_regression_model.pkl')

    print("\n" + "="*80)
    print("PIPELINE COMPLETADO EXITOSAMENTE")
    print("="*80)
    print(f"\nGráficos guardados en: {output_dir}/")
    print(f"Métricas guardadas en: reports/metrics/")
    print(f"Modelos guardados en: models/")

    return results_list, comparison_df


if __name__ == "__main__":
    results, comparison = run_pipeline()
