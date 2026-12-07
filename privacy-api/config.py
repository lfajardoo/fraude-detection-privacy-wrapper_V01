"""
Configuración centralizada para la API de Privacy Engineering
Fácil de ajustar sin afectar componentes individuales
"""

import os
import warnings

# ===== CONFIGURACIÓN DEL MODELO-PYTHON =====
# Leer de variable de entorno, con fallback a localhost
MODEL_API_BASE_URL = os.getenv("MODEL_API_BASE_URL", "http://localhost:8000")
MODEL_API_PREDICT_ENDPOINT = "/predict"
MODEL_API_HEALTH_ENDPOINT = "/health"
MODEL_API_FEATURES_ENDPOINT = "/features"

# Timeout en segundos para llamadas a modelo-python
MODEL_API_TIMEOUT = 10

# ===== CONFIGURACIÓN DE PRIVACIDAD DIFERENCIAL =====
# Mecanismos disponibles: "laplace", "gaussian"
DEFAULT_MECHANISM = "laplace"

# Parámetro epsilon (privacidad): valores más bajos = más privacidad, menos precisión
# Rango típico: [0.1, 10]. Valores comunes: 0.1, 0.5, 1.0, 2.0
EPSILON_FRAUD_PROBABILITY = 2.0  # Para la probabilidad de fraude
EPSILON_CONFIDENCE_SCORE = 2.0   # Para el score de confianza

# Delta (para Gaussian): típicamente muy pequeño
DELTA = 1e-6

# Bounds (límites) para normalizar ruido en valores [0, 1]
LOWER_BOUND_PROBABILITY = 0.0
UPPER_BOUND_PROBABILITY = 1.0
LOWER_BOUND_CONFIDENCE = 0.0
UPPER_BOUND_CONFIDENCE = 1.0

# ===== CONFIGURACIÓN DE LA API =====
PRIVACY_API_HOST = "0.0.0.0"
PRIVACY_API_PORT = 8001  # Puerto diferente al modelo-python (8000)

# ===== CONFIGURACIÓN DE LOGGING =====
DEBUG = True
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL

# ===== CONFIGURACIÓN DE CACHÉ Y RATE LIMITING =====
# Cache de resultados (para aplicar ruido consistente)
ENABLE_CACHE = False
CACHE_TTL_SECONDS = 300

# ===== CONFIGURACIÓN EXPERIMENTAL =====
# Aplicar privacidad diferencial también a is_fraud (clasificación binaria)?
APPLY_DP_TO_CLASSIFICATION = False

# ===== CONFIGURACIÓN DE EVALUACIÓN POR LOTES =====
# Umbral para binarizar fraud_probability → is_fraud en la evaluación
EVALUATION_THRESHOLD = 0.5
# Número máximo de transacciones por request de evaluación (protección DoS)
EVALUATION_MAX_TRANSACTIONS = 1000

# Cuando es True, la respuesta HTTP incluye valores originales y perturbados
# de las features de entrada para calcular métricas (MAE/RMSE de entrada).
# EN PRODUCCIÓN debe ser False: exponer estos valores filtra el input real.
EVALUATION_MODE = True

# ===== SELECTOR DE EPSILON_OUT POR ROL =====
# Entrada pública (no feature de la transacción) → ε del output shield.
# Valores PROVISIONALES: calibrar con la política real antes de producción.
ROL_EPSILON_OUT = {
    "analista":   0.5,   # PROVISIONAL: menos ε → más ruido → más protección
    "supervisor": 2.0,   # PROVISIONAL: más ε → menos ruido → menos protección
}
# Rol por defecto si la petición no lo trae: el más protegido (menor ε).
ROL_DEFAULT = "analista"

# ===== SELECTOR DE EPSILON_IN POR ROL + CONSTANTES DE LA COTA =====
# En mode=governed el ε del INPUT shield también depende SOLO del rol (info pública
# de la petición): nunca de la transacción, sus features, la probabilidad ni la
# predicción. Mismo principio que ROL_EPSILON_OUT.
# LAB ONLY: el rol NO está autenticado (lo declara el cliente en el body). Es una
# simplificación de laboratorio: quien pida "supervisor" obtiene el ε de supervisor.
# Valores PROVISIONALES: se calibrarán después. Con N_SALIDAS = 2 igualan
# ε_in = N_SALIDAS·ε_out en ambos roles (los dos lados de la cota coinciden).
ROL_EPSILON_IN = {
    "analista":   1.0,   # PROVISIONAL: = 2 · 0.5
    "supervisor": 4.0,   # PROVISIONAL: = 2 · 2.0
}

# Valores publicados por consulta con ruido independiente (fraud_probability y
# confidence_score): el lado de salida de la cota compone N_SALIDAS · ε_out.
N_SALIDAS = 2

# Línea base de ε_in (input shield) para mode=raw y mode=legacy, donde el rol no decide.
# Es el valor que usaba el governor fijo (PrivacyGovernor._EPSILON).
EPSILON_IN_BASELINE = 1.0


def validate_role_epsilons() -> None:
    """Valida las tablas de ε por rol. Se ejecuta al importar este módulo.

    - Cada rol (y ROL_DEFAULT) debe tener ε_in Y ε_out: si no, un selector fallaría
      solo para ese rol. Lanza ValueError.
    - Avisa (UserWarning) si ε_in > N_SALIDAS·ε_out: la garantía por consulta es
      min(ε_in, N_SALIDAS·ε_out), así que ese ε_in no tendría efecto sobre ella.
    """
    roles = set(ROL_EPSILON_IN) | set(ROL_EPSILON_OUT)
    faltan_in = sorted(roles - set(ROL_EPSILON_IN))
    faltan_out = sorted(roles - set(ROL_EPSILON_OUT))
    if faltan_in or faltan_out:
        raise ValueError(
            "ROL_EPSILON_IN y ROL_EPSILON_OUT deben definir los mismos roles. "
            f"Faltan en ROL_EPSILON_IN: {faltan_in}; faltan en ROL_EPSILON_OUT: {faltan_out}"
        )
    if ROL_DEFAULT not in roles:
        raise ValueError(
            f"ROL_DEFAULT={ROL_DEFAULT!r} no está en las tablas de ε por rol: {sorted(roles)}"
        )
    for rol in sorted(roles):
        eps_in, eps_out = ROL_EPSILON_IN[rol], ROL_EPSILON_OUT[rol]
        if eps_in > N_SALIDAS * eps_out:
            warnings.warn(
                f"rol {rol!r}: ε_in={eps_in} > N_SALIDAS·ε_out={N_SALIDAS}·{eps_out}"
                f"={N_SALIDAS * eps_out}. La garantía por consulta min(ε_in, N_SALIDAS·ε_out) "
                "la fija ε_out: este ε_in no tiene efecto sobre ella.",
                UserWarning,
                stacklevel=2,
            )


validate_role_epsilons()

