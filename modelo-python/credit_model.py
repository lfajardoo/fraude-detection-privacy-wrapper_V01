"""
Clase del modelo de impago de crédito - carga y realiza predicciones
"""
import joblib
import pandas as pd
import os

class CreditModel:
    def __init__(self, model_path='models'):
        """Inicializa y carga el modelo entrenado"""
        self.model = joblib.load(os.path.join(model_path, 'credit_model.pkl'))
        self.features = joblib.load(os.path.join(model_path, 'credit_features.pkl'))

    def predict(self, client_data: dict) -> dict:
        """
        Predice la probabilidad de impago de un cliente

        Args:
            client_data: Diccionario con las características del cliente

        Returns:
            Diccionario con la probabilidad de impago y la clase (umbral 0.5)
        """
        # Verificar que estén todas las características
        for feature in self.features:
            if feature not in client_data:
                raise ValueError(f"Característica faltante: {feature}")

        # DataFrame con las columnas en el orden correcto
        X = pd.DataFrame([[client_data[f] for f in self.features]], columns=self.features)

        # Probabilidad de impago (clase 1)
        default_probability = float(self.model.predict_proba(X)[0][1])

        return {
            'default_probability': default_probability,
            'is_default': int(default_probability >= 0.5)
        }

    def get_feature_names(self):
        """Retorna la lista de características requeridas"""
        return self.features
