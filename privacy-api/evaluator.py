"""
Batch evaluator — orchestrates all metrics over a labeled transaction set.

Responsibility: wire model_client + input shield + dp_layer + governor to the
metrics package and produce a structured evaluation report. Keeps metrics logic
in metrics/, keeps HTTP in app.py; this module only orchestrates.

La referencia de utilidad (sin ruido) es SIEMPRE la predicción del modelo sobre
las features limpias: equivale a la configuración de capas "ninguna" y es el
techo de utilidad. La "cadena" aplica, según `capas`, el input shield antes del
modelo y/o el output shield después, y se compara contra esa referencia.

To extend: add new metric calls inside evaluate() and include results in the
returned dict. The metrics/ package is the only place to add new formulas.
"""

import logging
import math
from typing import Any, Dict, List, Optional

from client import model_client
from config import EPSILON_IN_BASELINE, REPARTO_EPSILON_IN
from governor import GovernanceDecision, governor
from input_privacy_layer import input_dp_layer
import layer_config
from output_epsilon_selector import select_epsilon_in, select_epsilon_out
from privacy_layer import dp_layer
from reparto_epsilon import cargar_pesos_beta_j
from metrics import (
    classification_report,
    noise_summary,
    privacy_utility_summary,
)

logger = logging.getLogger(__name__)

_LABEL_KEY = "label"

# β_j cargados UNA vez al importar, igual que en app.py: solo si el reparto es
# "beta_j". Con "uniforme" queda None y el input shield reparte ε_in/n. Si el
# archivo falta o es incoherente, la importación falla (fail-fast), como en app.py.
# Esto hace que el eje de utilidad del evaluator (y de validacion/comparacion_capas)
# honre el reparto igual que la vía HTTP: antes solo se aplicaba uniforme.
_PESOS_BETA_J = cargar_pesos_beta_j() if REPARTO_EPSILON_IN == "beta_j" else None


class BatchEvaluator:
    """
    Evaluate the full privacy pipeline over a labeled transaction batch.

    Each item in labeled_transactions must be a flat dict that contains:
      - all model feature fields (Time, V1…V14, Amount)
      - a "label" key with the ground-truth class (0 = legitimate, 1 = fraud)

    The label is stripped before sending to the model.
    """

    def evaluate(
        self,
        labeled_transactions: List[Dict[str, Any]],
        mode: str = "governed",
        threshold: float = 0.5,
        mechanism: Optional[str] = None,
        rol: Optional[str] = None,
        capas: str = "ambas",
        *,
        epsilon_in: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Run the pipeline over the batch and return a full metrics report.

        Args:
            labeled_transactions: transactions with ground-truth "label" field.
            mode: "raw" | "legacy" | "governed" — which DP policy to apply.
            threshold: fraud_probability cutoff to binarise predictions.
            mechanism: override DP mechanism ("laplace" / "gaussian" / None).
            rol: rol público para el selector de ε; None → ROL_DEFAULT.
            capas: configuración de capas (Parte A). Decide si la cadena aplica el
                input shield y/o el output shield. Cuando la entrada está activa el
                ruido de entrada SÍ se aplica (cierra el pendiente histórico).
            epsilon_in: LAB ONLY. Fija ε_in (total del input shield) solo para esta
                corrida, sin tocar ROL_EPSILON_IN (p. ej. barridos de ε_in). None →
                el de siempre (rol en governed, línea base en raw/legacy). Se ignora
                si la entrada está apagada. Debe ser > 0 y finito.

        Returns:
            Structured report with noise, classification, and privacy metrics,
            plus which layers were active and with which ε.

        Raises:
            ValueError: si el rol no está en la tabla de ε por rol.
        """
        if not labeled_transactions:
            raise ValueError("labeled_transactions must not be empty")

        capas_cfg = layer_config.normalizar(capas)
        entrada_on = layer_config.entrada_activa(capas_cfg)
        salida_on = layer_config.salida_activa(capas_cfg) and mode in ("legacy", "governed")

        # ε del input shield cuando la entrada está activa: en governed lo fija el rol;
        # en raw/legacy la línea base. (Rol inválido → ValueError → 422 en /evaluate.)
        if epsilon_in is not None and not (math.isfinite(epsilon_in) and epsilon_in > 0):
            raise ValueError(f"epsilon_in debe ser > 0 y finito; recibido {epsilon_in!r}")
        if not entrada_on:
            epsilon_in = None
        elif epsilon_in is None:
            epsilon_in = select_epsilon_in(rol=rol) if mode == "governed" else EPSILON_IN_BASELINE

        # ε del output shield (solo para el reporte; _apply_dp lo recalcula igual).
        if salida_on:
            epsilon_out = select_epsilon_out(rol=rol) if mode == "governed" else governor._EPSILON
        else:
            epsilon_out = None

        y_true: List[int] = []
        y_pred_original: List[int] = []
        y_pred_dp: List[int] = []
        noise_pairs_prob: List[tuple] = []   # (clean_prob, chain_prob)
        risk_noise_pairs: List[tuple] = []   # (clean_prob, |clean - chain|)

        errors: List[str] = []

        for idx, item in enumerate(labeled_transactions):
            if _LABEL_KEY not in item:
                errors.append(f"Item {idx}: missing '{_LABEL_KEY}' field")
                continue

            true_label = int(item[_LABEL_KEY])
            features = {k: v for k, v in item.items() if k != _LABEL_KEY}

            try:
                # Referencia sin ruido (= capas "ninguna", techo de utilidad).
                clean = model_client.predict(features)
                # Cadena: input shield → modelo → output shield, según `capas`.
                if entrada_on:
                    # pesos = β_j cuando REPARTO_EPSILON_IN == "beta_j"; None = uniforme.
                    model_features = input_dp_layer.apply(
                        features, epsilon_in, pesos=_PESOS_BETA_J
                    )
                    chain = model_client.predict(model_features)
                else:
                    chain = dict(clean)
                if salida_on:
                    chain = self._apply_output_dp(chain.copy(), mode, mechanism, rol)
            except Exception as exc:
                errors.append(f"Item {idx}: model error — {exc}")
                continue

            clean_prob = float(clean["fraud_probability"])
            chain_prob = float(chain["fraud_probability"])

            y_true.append(true_label)
            y_pred_original.append(1 if clean_prob >= threshold else 0)
            y_pred_dp.append(1 if chain_prob >= threshold else 0)
            noise_pairs_prob.append((clean_prob, chain_prob))
            risk_noise_pairs.append((clean_prob, abs(clean_prob - chain_prob)))

        if not y_true:
            raise RuntimeError(
                f"No transactions processed successfully. Errors: {errors}"
            )

        orig_report = classification_report(y_true, y_pred_original)
        dp_report = classification_report(y_true, y_pred_dp)

        # Utility Retention keyed by each classification metric
        utility_key = "f1"  # primary utility proxy (imbalance-robust)
        pu_summary = privacy_utility_summary(
            utility_original=orig_report[utility_key],
            utility_with_dp=dp_report[utility_key],
            risk_noise_pairs=risk_noise_pairs,
        )

        return {
            "n_transactions": len(y_true),
            "n_errors": len(errors),
            "errors": errors,
            "mode": mode,
            "threshold": threshold,
            "capas": capas_cfg.value,
            "entrada_activa": entrada_on,
            "salida_activa": salida_on,
            "epsilon_in": epsilon_in,
            "reparto": REPARTO_EPSILON_IN if entrada_on else None,
            "epsilon_out": epsilon_out,
            "rol": rol if mode == "governed" else None,
            "noise_metrics": {
                "fraud_probability": noise_summary(noise_pairs_prob),
            },
            "classification_original": orig_report,
            "classification_with_dp": dp_report,
            "utility_retention": {
                metric: (
                    dp_report[metric] / orig_report[metric]
                    if orig_report.get(metric) and orig_report[metric] != 0
                    else None
                )
                for metric in ("accuracy", "f1", "informedness", "mcc")
            },
            "privacy_utility": pu_summary,
        }

    # ------------------------------------------------------------------
    def _apply_output_dp(
        self,
        prediction: Dict[str, Any],
        mode: str,
        mechanism: Optional[str],
        rol: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Apply the output shield (legacy/governed) to a single prediction dict."""
        if mode == "legacy":
            decision = governor.decide(mechanism=mechanism)
            return dp_layer.apply_dp_to_response(prediction, decision=decision)

        # governed — selector depende solo del rol (público).
        epsilon_out_selected = select_epsilon_out(rol=rol)
        decision = GovernanceDecision(
            mechanism=mechanism or governor._MECHANISM,
            epsilon=epsilon_out_selected,
            delta=governor._DELTA,
            budget_allowed=True,
            epsilon_in=None,
            epsilon_out=epsilon_out_selected,
        )
        return dp_layer.apply_dp_to_response(prediction, decision=decision)


# Module-level singleton — same pattern as model_client / dp_layer
batch_evaluator = BatchEvaluator()
