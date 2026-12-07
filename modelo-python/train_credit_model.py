"""
Script para entrenar un modelo simple (XGBoost) de probabilidad de impago.
Modelo educativo - usa el dataset UCI Credit Card sin limpieza ni escalado.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier
import joblib
import os

def train_credit_model():
    print("Cargando dataset...")
    df = pd.read_csv('dataset/UCI_Credit_Card.csv')
    print(f"Dataset: {len(df)} registros")

    # Separar características y target (se elimina el ID)
    target = 'default.payment.next.month'
    X = df.drop(columns=['ID', target])
    y = df[target]
    feature_cols = list(X.columns)

    # Dividir en train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nEntrenando modelo (XGBoost)...")
    model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                          objective="binary:logistic", random_state=42)
    model.fit(X_train, y_train)

    # Evaluar
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print(f"Accuracy en test: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC en test: {roc_auc_score(y_test, y_proba):.4f}")

    # Guardar modelo y lista de características
    print("\nGuardando modelo...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/credit_model.pkl')
    joblib.dump(feature_cols, 'models/credit_features.pkl')

    print("✓ Modelo entrenado y guardado exitosamente!")
    print("  - models/credit_model.pkl")
    print("  - models/credit_features.pkl")

    return model, feature_cols

if __name__ == "__main__":
    train_credit_model()
