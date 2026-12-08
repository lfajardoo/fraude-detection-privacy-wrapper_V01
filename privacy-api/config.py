"""
Configuración centralizada para la API de Privacy Engineering
Fácil de ajustar sin afectar componentes individuales
"""

import os
import warnings
from pathlib import Path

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

# ===== CONJUNTO DE IMPORTANCIA (cálculo offline de β_j) =====
# Conjunto etiquetado congelado: filas de X_test del split reproducido de
# modelo-python/train_model.py (nunca usadas en model.fit). Lo genera
# validacion/generar_conjunto_importancia.py. Solo lo leen las herramientas offline;
# el wrapper NO lo lee al atender una petición.
REPO_ROOT = Path(__file__).resolve().parents[1]
CONJUNTO_IMPORTANCIA_FRAUDE = REPO_ROOT / "modelo-python" / "dataset" / "conjunto_importancia_fraude.csv"

# ===== IMPORTANCIA POR PERMUTACIÓN (reparto β_j — cálculo futuro, offline) =====
# Métrica con la que se mide la caída al permutar cada feature. Claves = modelo.
# Nombres de scorer de scikit-learn, se pasan tal cual a permutation_importance(scoring=...).
# Modelo de crédito: pendiente (no se usa hoy); añadir su clave cuando se incorpore.
IMPORTANCIA_METRICA = {
    "fraude": "roc_auc",            # AUC-ROC
}
# Alternativa fija por modelo, decidida una vez offline (nunca por consulta).
IMPORTANCIA_METRICA_FALLBACK = {
    "fraude": "average_precision",  # AUC-PR, si la principal no discrimina
}
IMPORTANCIA_METRICAS_PERMITIDAS = ("roc_auc", "average_precision")
IMPORTANCIA_UMBRAL_DISCRIMINA = 0.55   # PROVISIONAL: por debajo ≈ azar → usar fallback
IMPORTANCIA_N_REPETICIONES = 30        # PROVISIONAL: repeticiones de permutación
IMPORTANCIA_SEED = 42
# Features perturbadas por el input shield (= claves de FEATURE_BOUNDS).
IMPORTANCIA_N_FEATURES = 15
# Piso por feature del reparto β_j: ningún β_j queda por debajo. Requiere N·piso <= 1.
IMPORTANCIA_PISO_BETA = 0.02           # PROVISIONAL: ajustar con los primeros resultados
# β_j congelados (salida de validacion/calcular_beta_j.py). Versionado en git.
BETA_J_FRAUDE = Path(__file__).resolve().parent / "validacion" / "beta_j_fraude.json"

# ===== REPARTO DE ε_in ENTRE FEATURES (input shield) =====
# "uniforme": ε_in/n por feature (comportamiento original). "beta_j": ε_j = β_j · ε_in(rol),
# con β_j cargados UNA vez al arrancar desde BETA_J_FRAUDE. Mantener "uniforme" hasta decidir
# con el experimento.
REPARTO_EPSILON_IN = "uniforme"
REPARTO_EPSILON_IN_VALIDOS = ("uniforme", "beta_j")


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


def validate_importancia_config() -> None:
    """Valida la config de importancia por permutación. Se ejecuta al importar este módulo.

    - IMPORTANCIA_METRICA debe tener el modelo "fraude"; cada métrica (principal y
      fallback) debe estar en IMPORTANCIA_METRICAS_PERMITIDAS, y cada modelo debe tener
      fallback. Lanza ValueError.
    - IMPORTANCIA_UMBRAL_DISCRIMINA en [0, 1], IMPORTANCIA_N_REPETICIONES entero positivo
      e IMPORTANCIA_PISO_BETA >= 0 con N·piso <= 1. Lanza ValueError.
    - Avisa (UserWarning) si IMPORTANCIA_UMBRAL_DISCRIMINA <= 0.5: un umbral de
      "discrimina" por debajo del azar es sospechoso.
    """
    if "fraude" not in IMPORTANCIA_METRICA:
        raise ValueError("IMPORTANCIA_METRICA debe definir la clave 'fraude'")
    for modelo, metrica in IMPORTANCIA_METRICA.items():
        if metrica not in IMPORTANCIA_METRICAS_PERMITIDAS:
            raise ValueError(
                f"IMPORTANCIA_METRICA[{modelo!r}]={metrica!r} no está permitida: "
                f"{IMPORTANCIA_METRICAS_PERMITIDAS}"
            )
        if modelo not in IMPORTANCIA_METRICA_FALLBACK:
            raise ValueError(f"IMPORTANCIA_METRICA_FALLBACK no define fallback para {modelo!r}")
        fallback = IMPORTANCIA_METRICA_FALLBACK[modelo]
        if fallback not in IMPORTANCIA_METRICAS_PERMITIDAS:
            raise ValueError(
                f"IMPORTANCIA_METRICA_FALLBACK[{modelo!r}]={fallback!r} no está permitida: "
                f"{IMPORTANCIA_METRICAS_PERMITIDAS}"
            )
    if not 0 <= IMPORTANCIA_UMBRAL_DISCRIMINA <= 1:
        raise ValueError(
            f"IMPORTANCIA_UMBRAL_DISCRIMINA={IMPORTANCIA_UMBRAL_DISCRIMINA} debe estar en [0, 1]"
        )
    if not isinstance(IMPORTANCIA_N_REPETICIONES, int) or isinstance(IMPORTANCIA_N_REPETICIONES, bool) \
            or IMPORTANCIA_N_REPETICIONES <= 0:
        raise ValueError(
            f"IMPORTANCIA_N_REPETICIONES={IMPORTANCIA_N_REPETICIONES!r} debe ser un entero positivo"
        )
    if not 0 <= IMPORTANCIA_PISO_BETA or IMPORTANCIA_N_FEATURES * IMPORTANCIA_PISO_BETA > 1:
        raise ValueError(
            f"IMPORTANCIA_PISO_BETA={IMPORTANCIA_PISO_BETA} debe ser >= 0 y "
            f"IMPORTANCIA_N_FEATURES·piso <= 1 (N={IMPORTANCIA_N_FEATURES})"
        )
    if IMPORTANCIA_UMBRAL_DISCRIMINA <= 0.5:
        warnings.warn(
            f"IMPORTANCIA_UMBRAL_DISCRIMINA={IMPORTANCIA_UMBRAL_DISCRIMINA} <= 0.5: un umbral "
            "de 'discrimina' por debajo del azar es sospechoso.",
            UserWarning,
            stacklevel=2,
        )


def validate_reparto_epsilon_in() -> None:
    """Valida REPARTO_EPSILON_IN. Se ejecuta al importar este módulo. Lanza ValueError."""
    if REPARTO_EPSILON_IN not in REPARTO_EPSILON_IN_VALIDOS:
        raise ValueError(
            f"REPARTO_EPSILON_IN={REPARTO_EPSILON_IN!r} no es válido; "
            f"use uno de {REPARTO_EPSILON_IN_VALIDOS}"
        )


validate_role_epsilons()
validate_importancia_config()
validate_reparto_epsilon_in()

