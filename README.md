# Clasificación de Sentimientos a través de Machine Learning

Proyecto académico que implementa un pipeline MLOps completo para clasificar sentimientos en reseñas de productos Amazon. Se comparan tres algoritmos: **Árbol de Decisión**, **OneR** y **Regresión Logística**.

---

## 📋 Resumen del Proyecto

| Aspecto | Detalle |
|---------|---------|
| **Dataset** | 17,340 reseñas de Amazon (positive, neutral, negative) |
| **Algoritmos** | Decision Tree, OneR, Logistic Regression |
| **Métricas** | Accuracy, Precision, Recall, F1-Score, ROC-AUC, Matriz de Confusión |
| **Framework** | Python + scikit-learn |

---

## 🏗️ Arquitectura del Pipeline MLOps

```
Data Ingestion → Preprocessing → Feature Engineering → Model Training → Evaluation → Comparison
```

### Fases del Pipeline

1. **Data Ingestion**: Carga del dataset desde CSV
2. **Preprocessing**: Limpieza de texto (minúsculas, eliminación de caracteres especiales)
3. **Feature Engineering**: Vectorización TF-IDF con 3,000 features y bigramas
4. **Model Training**: Entrenamiento de los tres modelos con class_weight='balanced'
5. **Evaluation**: Matriz de confusión y curvas ROC-AUC (One-vs-Rest)
6. **Comparison**: Tabla comparativa y gráfico visual

---

## 📁 Estructura del Proyecto

```
taller-clasifiacion-sentimientos/
├── main.py                        # Pipeline principal (orquesta todo)
├── requirements.txt               # Dependencias Python
├── amazon_reviews.csv             # Dataset original
│
├── data/
│   └── raw/                        # Dataset en bruto
│
├── notebooks/
│   └── EDA.ipynb                   # Análisis Exploratorio de Datos
│
├── src/
│   ├── data/
│   │   └── preprocessing.py       # Limpieza y train/test split
│   ├── features/
│   │   └── feature_engineering.py  # TF-IDF vectorizer
│   ├── models/
│   │   ├── decision_tree.py        # Modelo Árbol de Decisión
│   │   ├── OneR.py                 # Modelo OneR (One Rule)
│   │   └── logistic_regression.py  # Modelo Regresión Logística
│   └── evaluation/
│       └── evaluation.py           # Matriz de confusión, ROC-AUC
│
├── models/                         # Modelos entrenados (serializados)
│
├── reports/
│   ├── figures/                    # Gráficos (confusión, ROC, wordclouds)
│   └── metrics/
│       └── comparison.csv          # Métricas comparativas
│
└── construccion-informe/
    ├── main.tex                    # Informe LaTeX
    └── referencias.bib             # Referencias bibliográficas
```

---

## 🚀 Instalación y Uso

### 1. Clonar el repositorio

```bash
git clone https://github.com/SebastianLizarazo/taller-clasifiacion-sentimientos.git
cd taller-clasifiacion-sentimientos
```

### 2. Crear entorno virtual (recomendado)

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/Mac
python -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Ejecutar el pipeline

```bash
python main.py
```

**Salida esperada:**
```
================================================================================
PIPELINE MLOps - CLASIFICACIÓN DE SENTIMIENTOS
================================================================================

[1/6] DATA INGESTION
----------------------------------------
Dataset cargado: 17340 registros

[2/6] PREPROCESSING
----------------------------------------
Después de limpieza: 17321 registros
Train: 13856 | Test: 3465

[3/6] FEATURE ENGINEERING (TF-IDF)
----------------------------------------
TF-IDF features: 3000 términos

[4/6] MODEL TRAINING
----------------------------------------
--- Decision Tree ---
--- OneR ---
--- Logistic Regression ---

[5/6] EVALUATION
----------------------------------------
Matrices de confusión y curvas ROC guardadas

[6/6] MODEL COMPARISON
----------------------------------------
             Modelo  Accuracy  Precision   Recall  F1-Score  AUC-ROC
      Decision_Tree  0.710823   0.737242 0.710823  0.714582 0.788904
               OneR  0.548629   0.300994 0.548629  0.388723 0.500000
Logistic_Regression  0.827417   0.844107 0.827417  0.833115 0.934853

MEJOR MODELO (por AUC-ROC): Logistic_Regression

================================================================================
PIPELINE COMPLETADO EXITOSAMENTE
================================================================================
```

### 5. Ver los gráficos generados

Los gráficos se guardan automáticamente en `reports/figures/`:
- `Decision_Tree_confusion_matrix.png`
- `Decision_Tree_roc_curve.png`
- `OneR_confusion_matrix.png`
- `OneR_roc_curve.png`
- `Logistic_Regression_confusion_matrix.png`
- `Logistic_Regression_roc_curve.png`
- `model_comparison.png`

---

## 📊 Resultados

| Modelo | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|--------|----------|-----------|--------|----------|---------|
| Decision Tree | 0.711 | 0.737 | 0.711 | 0.715 | 0.789 |
| OneR | 0.549 | 0.301 | 0.549 | 0.389 | 0.500 |
| **Logistic Regression** | **0.827** | **0.844** | **0.827** | **0.833** | **0.935** |

**Conclusión**: La Regresión Logística es el mejor modelo con AUC-ROC de 0.935.

---

## ⚙️ Configuración de Modelos

### Árbol de Decisión
```python
DecisionTreeClassifier(
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight='balanced'
)
```

### OneR
Genera reglas basadas en un único feature. Cada bin discretizado tiene una regla de predicción.

### Regresión Logística
```python
LogisticRegression(
    max_iter=1000,
    solver='lbfgs',
    class_weight='balanced'
)
```

---

## 📝 Nota sobre Regresión Lineal

**¿Por qué se usa Regresión Logística y no Regresión Lineal?**

Regresión Lineal produce outputs **continuos** (ej: predicción de precios), mientras que este es un problema de **clasificación** con 3 clases discretas (positive, neutral, negative). La Regresión Logística estima probabilidades mediante la función sigmoide, siendo el algoritmo apropiado para clasificación multiclase.

---

## 📚 Recursos Adicionales

- **Informe LaTeX**: Ver `construccion-informe/main.tex`
- **EDA**: Abrir `notebooks/EDA.ipynb` en Jupyter para análisis interactivo
- **Dataset**: [Kaggle - Twitter Emotion CSV](https://www.kaggle.com/datasets/backend5cds/twitter-emotion-csv)

---

## 👥 Autores

- **Jazmin Dajerly Moreno Galindo** — jazmin.moreno01@uptc.edu.co
- **Sebastian David Lizarazo Duarte** — sebastian.lizarazo03@uptc.edu.co

Universidad Pedagógica y Tecnológica de Colombia, Sogamoso, Colombia.

---

## 📄 Licencia

Este proyecto es académico y se comparte para fines educativos.