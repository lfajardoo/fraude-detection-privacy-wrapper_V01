"""
API de Privacy Engineering que envuelve modelo-python
Consume predicciones del modelo y aplica privacidad diferencial
Arquitectura modular: cambios en privacy_layer, client o config sin afectar este archivo
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
import uvicorn
import logging
#from __future__ import annotations

# Importar componentes modulares
from client import model_client
from privacy_layer import dp_layer
from input_privacy_layer import InputPrivacyLayer, FEATURE_BOUNDS
from governor import GovernanceDecision, governor
from output_epsilon_selector import select_epsilon_in, select_epsilon_out
from evaluator import batch_evaluator
from config import (
    PRIVACY_API_HOST, PRIVACY_API_PORT, LOG_LEVEL, EVALUATION_MAX_TRANSACTIONS,
    EVALUATION_THRESHOLD, EVALUATION_MODE, ROL_DEFAULT, N_SALIDAS, EPSILON_IN_BASELINE,
)

# Configurar logging
logging.basicConfig(level=LOG_LEVEL)
logger = logging.getLogger(__name__)

# Singleton de la capa de privacidad en entrada
input_dp_layer = InputPrivacyLayer()

# ===== INICIALIZAR API =====
app = FastAPI(
    title="API de Detección de Fraude con Privacy Engineering",
    description="API que envuelve modelo-python con privacidad diferencial (diffprivlib)",
    version="2.0.0"
)

# ===== MODELOS DE DATOS =====
class Transaction(BaseModel):
    """Modelo de entrada: características de una transacción"""
    Time: float = Field(..., description="Tiempo desde primera transacción")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    Amount: float = Field(..., description="Monto de la transacción")
    epsilon_in: Optional[float] = Field(None, ge=0.0, description="LAB ONLY: override del epsilon_in del input shield para barridos. En mode=governed se IGNORA (el rol decide).")
    epsilon_out: Optional[float] = Field(None, ge=0.0, description="LAB ONLY: override del epsilon del output shield para barridos. En mode=governed se IGNORA (el selector decide).")
    # LAB ONLY: el rol no está autenticado. Es una simplificación de laboratorio.
    # Sólo info pública: nunca aceptar p/conf/features para calcular ε_in ni ε_out.
    rol: Optional[str] = Field(None, description="Rol del cliente para los selectores de ε_in y ε_out (mode=governed). Si falta, se usa ROL_DEFAULT.")

    class Config:
        json_schema_extra = {
            "example": {
                "Time": 0.0,
                "V1": -1.35,
                "V2": -0.07,
                "V3": 2.53,
                "V4": 1.38,
                "V5": -0.33,
                "V6": 0.46,
                "V7": 0.24,
                "V8": 0.10,
                "V9": 0.36,
                "V10": 0.09,
                "V11": -0.55,
                "V12": -0.62,
                "V13": -0.99,
                "V14": -0.31,
                "Amount": 149.62
            }
        }

def _prediction_values(response: Dict[str, Any]) -> Dict[str, Any]:
   """Extraer únicamente el contrato común de una predicción."""
   return {
       "is_fraud": int(response.get("is_fraud")),
       "fraud_probability": float(response.get("fraud_probability")),
       "confidence_score": float(response.get("confidence_score")),
   }


# ===== LIFECYCLE EVENTS =====
@app.on_event("startup")
def startup_event():
    """Verificar disponibilidad del modelo-python al iniciar"""
    logger.info("\n" + "="*70)
    logger.info("  API de Privacy Engineering - Startup")
    logger.info("="*70)

    if model_client.health():
        logger.info("Modelo-python: Disponible y sano")
    else:
        logger.warning("⚠ Modelo-python: No disponible (verifica que está corriendo en puerto 8000)")


# ===== ENDPOINTS =====
@app.get("/")
def root():
    """Información de la API"""
    return {
        "service": "API de Privacy Engineering (Fraude Detection v2.0)",
        "description": "Envuelve modelo-python con privacidad diferencial",
        "mode": "privacy-aware-predictions",
        "endpoints": {
            "root": "/ (GET)",
            "health": "/health (GET)",
            "privacy-info": "/privacy-info (GET)",
            "predict": "/predict (POST)",
            "predict-laplace": "/predict-laplace (POST)",
            "predict-gaussian": "/predict-gaussian (POST)",
            "evaluate": "/evaluate (POST)",
        }
    }


@app.get("/health")
def health_check():
    """Verificar salud de la API y disponibilidad del modelo"""
    model_healthy = model_client.health()
    return {
        "status": "healthy" if model_healthy else "degraded",
        "model_available": model_healthy,
        "privacy_layer_ready": True,
    }


@app.get("/privacy-info")
def privacy_info():
    """Obtener información sobre configuración de privacidad diferencial"""
    return {
        "privacy_engineering": "Differential Privacy (diffprivlib)",
        "configuration": dp_layer.get_info(),
        "description": {
            "epsilon": "Parámetro de privacidad. Menor = más privacidad, menos precisión",
            "delta": "Probabilidad de fallo de privacidad (típicamente muy pequeño)",
            "mechanism": "Laplace o Gaussian para añadir ruido calibrado",
        }
    }


@app.post("/predict")
def predict_with_dp(
    transaction: Transaction,
    mode: str = "governed",
    compare_modes: bool = False,
    mechanism: Optional[str] = None,
):
    """
    Predicción con privacidad diferencial: una sola respuesta por request.

    FLUJO:
    1. El rol (info pública, sin autenticar: LAB ONLY) se valida en todos los modos
       (inválido → 422) y fija ε_in y ε_out en mode=governed. Ninguno de los dos
       selectores ve la transacción, sus features ni la predicción.
       En raw/legacy ε_in = EPSILON_IN_BASELINE (o el override LAB ONLY epsilon_in).
    2. Input shield: ruido sobre las features con ε_in, sorteado UNA vez por request
       (con compare_modes se aplica una vez, con el ε_in del modo pedido)
    3. Llamar al modelo UNA sola vez (determinista) con las features perturbadas
    4. privacy_layer aplica ruido de salida con ε_out UNA vez por modo solicitado
    5. Retornar respuesta estructurada por capa conceptual; privacy_accounting
       reporta ε_in, ε_out y epsilon_teorico_consulta = min(ε_in, N_SALIDAS·ε_out)
       (en raw solo ε_in, porque no hay output shield)
    """
    try:
        transaction_dict = transaction.model_dump(exclude={"epsilon_in", "epsilon_out", "rol"})
        selected_mode = mode.lower()
        if selected_mode not in {"raw", "legacy", "governed"}:
            raise ValueError("mode debe ser raw, legacy o governed")

        # El rol decide ε_in y ε_out (en governed). Se valida en TODOS los modos y antes
        # de tocar el modelo; rol inválido → 422. Ambos selectores reciben el mismo rol.
        rol_selected = transaction.rol if transaction.rol is not None else ROL_DEFAULT
        try:
            epsilon_in_selected = select_epsilon_in(rol=rol_selected)
            epsilon_out_selected = select_epsilon_out(rol=rol_selected)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        # ε_in del input shield según el modo:
        #  - governed: lo fija el rol. transaction.epsilon_in se IGNORA (igual que
        #    transaction.epsilon_out) para preservar la independencia dato → ε.
        #  - raw/legacy: línea base EPSILON_IN_BASELINE; el override LAB ONLY
        #    transaction.epsilon_in se respeta para barridos. El rol no interviene.
        if selected_mode == "governed":
            epsilon_in_input = epsilon_in_selected
        elif transaction.epsilon_in is not None:
            epsilon_in_input = transaction.epsilon_in
        else:
            epsilon_in_input = EPSILON_IN_BASELINE

        # Input DP: el vector de ruido de entrada se sortea UNA vez por request
        # (antes del modelo) → noise_resampled_per = "request"
        perturbed_dict, input_detail = input_dp_layer.apply_with_detail(transaction_dict, epsilon_in=epsilon_in_input)
        _n_perturbed = len([f for f in FEATURE_BOUNDS if f in transaction_dict])

        # 1. modelo-python: predice una sola vez (la predicción es determinista)
        model_prediction = model_client.predict(perturbed_dict)

        raw_result = model_prediction.copy()
        legacy_decision = governor.decide(mechanism=mechanism)
        if transaction.epsilon_out is not None:
            legacy_decision.epsilon = transaction.epsilon_out

        # En governed ε_out lo fija el rol: transaction.epsilon_out se IGNORA.
        governed_decision = GovernanceDecision(
            mechanism=mechanism or governor._MECHANISM,
            epsilon=epsilon_out_selected,
            delta=governor._DELTA,
            budget_allowed=True,  # P4 eliminada: siempre se permite consumir
            epsilon_in=None,      # el input shield ya aplicó su ε_in; privacy_layer no lo lee
            epsilon_out=epsilon_out_selected,
        )

        legacy_result = None
        governed_result = None
        if compare_modes or selected_mode == "legacy":
            legacy_result = dp_layer.apply_dp_to_response(
                model_prediction.copy(), decision=legacy_decision
            )
        if compare_modes or selected_mode == "governed":
            governed_result = dp_layer.apply_dp_to_response(
                model_prediction.copy(), decision=governed_decision
            )
        result_with_dp = {
            "raw": raw_result,
            "legacy": legacy_result,
            "governed": governed_result,
        }[selected_mode]
        selected_decision = {
            "legacy": legacy_decision,
            "governed": governed_decision,
        }.get(selected_mode)

        orig_prob = float(model_prediction["fraud_probability"])
        orig_conf = float(model_prediction["confidence_score"])
        orig_is_fraud = int(model_prediction["is_fraud"])
        noisy_prob = float(result_with_dp.get("fraud_probability"))
        noisy_conf = float(result_with_dp.get("confidence_score"))
        # Derive is_fraud from the noisy probability (the DP-protected decision)
        noisy_is_fraud = 1 if noisy_prob > 0.5 else 0

        ground_truth: Dict[str, Any] = {
            "is_fraud": orig_is_fraud,
            "fraud_probability": orig_prob,
            "confidence_score": orig_conf,
        }
        applied_to_fields = (
            []
            if selected_mode == "raw"
            else ["fraud_probability", "confidence_score"]
        )
        # ε efectivo del output shield
        if selected_decision is None:
            epsilon_out = 0.0
        elif selected_decision.epsilon_out is not None:
            epsilon_out = selected_decision.epsilon_out
        else:
            epsilon_out = selected_decision.epsilon

        response: Dict[str, Any] = {
            "request_context": {
                "endpoint_mode": selected_mode,
                "compare_modes": compare_modes,
                "feature_count": _n_perturbed,
            },
            "ground_truth": ground_truth,
            "input_shield": {
                "mechanism": input_dp_layer.mechanism,
                "epsilon_in_total": epsilon_in_input,
                "epsilon_per_feature": epsilon_in_input / _n_perturbed if _n_perturbed > 0 else 0.0,
                # ruido de entrada sorteado UNA vez por request (antes del modelo)
                "noise_resampled_per": "request",
                "perturbation_detail": input_detail if EVALUATION_MODE else None,
            },
            "output_shield": {
                "mechanism": selected_decision.mechanism if selected_decision is not None else None,
                "epsilon_out": epsilon_out,
                "applied_to_fields": applied_to_fields,
                "sample": {
                    "is_fraud": noisy_is_fraud,
                    "fraud_probability": noisy_prob,
                    "confidence_score": noisy_conf,
                    "message": result_with_dp.get("message", ""),
                },
            },
            "privacy_accounting": {
                "epsilon_in_total": epsilon_in_input,
                "epsilon_out": epsilon_out,
                "delta": selected_decision.delta if selected_decision is not None else 0.0,
                "rol": rol_selected if selected_mode == "governed" else None,
                # n_sal = N_SALIDAS en governed/legacy (fraud_probability + confidence_score);
                # 0 en raw (sin output shield).
                "n_sal": 0 if selected_mode == "raw" else N_SALIDAS,
                # Garantía por consulta tras composición básica del output shield:
                #   min(ε_entrada, n_sal · ε_out)   (post-procesamiento no cambia ε_in)
                # En raw: solo ε_entrada (no hay output shield).
                "epsilon_teorico_consulta": (
                    epsilon_in_input if selected_mode == "raw"
                    else min(epsilon_in_input, N_SALIDAS * epsilon_out)
                ),
            },
        }

        if compare_modes:
            response["mode_comparison"] = {
                "legacy": _prediction_values(legacy_result),
                "governed": _prediction_values(governed_result),
            }

        logger.info("Predicción completada con una respuesta de ruido DP")
        return response

    except HTTPException:
        raise

    except ConnectionError as e:
        logger.error(f"Error de conexión: {e}")
        raise HTTPException(
            status_code=503,
            detail="Modelo-python no disponible. ¿Está ejecutándose?"
        )

    except ValueError as e:
        logger.error(f"Error de validación: {e}")
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        logger.error(f"Error inesperado: {e}")
        raise HTTPException(status_code=500, detail=f"Error interno: {str(e)}")


@app.post("/predict-laplace")
def predict_laplace(transaction: Transaction):
    """Alias: fuerza Laplace sin modificar estado global."""
    return predict_with_dp(transaction, mechanism="laplace")


@app.post("/predict-gaussian")
def predict_gaussian(transaction: Transaction):
    """Alias: fuerza Gaussian sin modificar estado global."""
    return predict_with_dp(transaction, mechanism="gaussian")


# ===== EVALUATION ENDPOINT =====

class LabeledTransaction(BaseModel):
    """Single transaction with ground-truth label for batch evaluation."""
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    Amount: float
    label: int = Field(..., ge=0, le=1, description="Ground-truth class: 0=legitimate, 1=fraud")


class EvaluationRequest(BaseModel):
    """Request body for POST /evaluate."""
    transactions: List[LabeledTransaction] = Field(
        ..., min_length=1, description="Labeled transactions for evaluation"
    )
    mode: str = Field("governed", description="DP mode: raw | legacy | governed")
    threshold: float = Field(
        EVALUATION_THRESHOLD, ge=0.0, le=1.0,
        description="Probability threshold to binarise predictions"
    )
    mechanism: Optional[str] = Field(None, description="Override DP mechanism")
    rol: Optional[str] = Field(None, description="Rol público del cliente para el selector de ε_out. None → ROL_DEFAULT.")


@app.post("/evaluate")
def evaluate(request: EvaluationRequest):
    """
    Batch evaluation: run all privacy-utility metrics over a labeled dataset.

    Returns noise metrics (MAE, RMSE), classification metrics (Accuracy, FNR,
    F1, Informedness, MCC), utility retention per metric, and risk-noise
    correlation — for both the original model and the DP-protected output.
    """
    if len(request.transactions) > EVALUATION_MAX_TRANSACTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Too many transactions: max {EVALUATION_MAX_TRANSACTIONS}, "
                   f"got {len(request.transactions)}",
        )

    labeled = [t.model_dump() for t in request.transactions]

    try:
        report = batch_evaluator.evaluate(
            labeled_transactions=labeled,
            mode=request.mode,
            threshold=request.threshold,
            mechanism=request.mechanism,
            rol=request.rol,
        )
        return report

    except ConnectionError as e:
        logger.error(f"Error de conexión en evaluación: {e}")
        raise HTTPException(
            status_code=503,
            detail="Modelo-python no disponible. ¿Está ejecutándose?"
        )

    except ValueError as e:
        # Rol inválido (u otro ValueError del evaluator): 422
        logger.error(f"Error de validación en evaluación: {e}")
        raise HTTPException(status_code=422, detail=str(e))

    except RuntimeError as e:
        logger.error(f"Error de evaluación: {e}")
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        logger.error(f"Error inesperado en evaluación: {e}")
        raise HTTPException(status_code=500, detail=f"Error interno: {str(e)}")


# ===== MAIN =====
if __name__ == "__main__":
    print("\n" + "="*70)
    print("  API de Privacy Engineering - Detección de Fraude v2.0")
    print("="*70)
    print(f"\n Consumiendo modelo desde: {model_client.base_url}")
    print(f"  Privacidad Diferencial: {dp_layer.mechanism.upper()}")
    #print(f"\n Iniciando servidor en http://{PRIVACY_API_HOST}:{PRIVACY_API_PORT}")
    #print(f" Documentación: http://localhost:{PRIVACY_API_PORT}/docs")
    #print("="*70 + "\n")

    uvicorn.run(app, host=PRIVACY_API_HOST, port=PRIVACY_API_PORT)

