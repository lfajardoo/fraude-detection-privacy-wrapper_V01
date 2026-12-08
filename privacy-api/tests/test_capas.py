"""Nivel 1: configuración de capas (Parte A) y rechazo del Gaussiano (Parte B).

- layer_config: parseo, actividad por capa, gating de laboratorio.
- batch_evaluator: aplica input shield solo cuando la capa de entrada está activa
  y reporta qué capas estuvieron activas y con qué ε.
- auditar_capas_por_rol: se niega a auditar un mecanismo que no sea Laplace.
"""

import pytest

import config
import layer_config
from layer_config import Capas


# ---------------------------------------------------------------------------
# layer_config
# ---------------------------------------------------------------------------

def test_default_es_ambas():
    assert layer_config.normalizar(None) is Capas.AMBAS
    assert layer_config.CAPAS_DEFAULT is Capas.AMBAS


@pytest.mark.parametrize("valor,entrada,salida", [
    ("ambas", True, True),
    ("solo_entrada", True, False),
    ("solo_salida", False, True),
    ("ninguna", False, False),
])
def test_actividad_por_capa(valor, entrada, salida):
    assert layer_config.entrada_activa(valor) is entrada
    assert layer_config.salida_activa(valor) is salida


def test_capas_invalida():
    with pytest.raises(layer_config.ConfiguracionCapasInvalida):
        layer_config.normalizar("mitad")


@pytest.mark.parametrize("valor,requiere", [
    ("ambas", False), ("solo_entrada", False),
    ("solo_salida", True), ("ninguna", True),
])
def test_requiere_laboratorio(valor, requiere):
    """Exponen features sin proteger al modelo exactamente las que apagan la entrada."""
    assert layer_config.requiere_laboratorio(valor) is requiere


def test_laboratorio_gating(monkeypatch):
    # Fuera de laboratorio, las configuraciones que exponen features se rechazan.
    monkeypatch.setattr(config, "EVALUATION_MODE", False)
    for ok in ("ambas", "solo_entrada"):
        assert layer_config.validar_laboratorio(ok).value == ok
    for malo in ("solo_salida", "ninguna"):
        with pytest.raises(layer_config.RequiereLaboratorio):
            layer_config.validar_laboratorio(malo)
    # En laboratorio, todas pasan.
    monkeypatch.setattr(config, "EVALUATION_MODE", True)
    for c in ("ambas", "solo_entrada", "solo_salida", "ninguna"):
        assert layer_config.validar_laboratorio(c).value == c


# ---------------------------------------------------------------------------
# batch_evaluator: ruido de entrada solo cuando la capa de entrada está activa
# ---------------------------------------------------------------------------

_MODELO = {"is_fraud": 1, "fraud_probability": 0.80, "confidence_score": 0.90,
           "message": "FRAUDE DETECTADO"}

_TX = {"Time": 0.0, "V1": 1.0, "V2": 1.0, "V3": 1.0, "V4": 1.0, "V5": 1.0,
       "V6": 1.0, "V7": 1.0, "V8": 1.0, "V9": 1.0, "V10": 1.0, "V11": 1.0,
       "V12": 1.0, "V13": 1.0, "V14": 1.0, "Amount": 100.0, "label": 1}


@pytest.mark.parametrize("capas,entrada,salida", [
    ("ambas", True, True),
    ("solo_entrada", True, False),
    ("solo_salida", False, True),
    ("ninguna", False, False),
])
def test_evaluator_aplica_input_solo_si_entrada_activa(capas, entrada, salida, monkeypatch):
    import evaluator as ev

    llamadas_input = {"n": 0}
    real_apply = ev.input_dp_layer.apply

    def spy_apply(features, epsilon_in, delta=1e-6):
        llamadas_input["n"] += 1
        return real_apply(features, epsilon_in, delta)

    monkeypatch.setattr(ev.model_client, "predict", lambda feats: dict(_MODELO))
    monkeypatch.setattr(ev.input_dp_layer, "apply", spy_apply)

    rep = ev.batch_evaluator.evaluate(
        [dict(_TX)], mode="governed", rol="supervisor", capas=capas,
    )
    assert rep["capas"] == capas
    assert rep["entrada_activa"] is entrada
    assert rep["salida_activa"] is salida
    # El input shield se invoca si y solo si la entrada está activa.
    assert (llamadas_input["n"] > 0) is entrada
    # ε reportado: valor del rol si la capa está activa, None si no.
    assert (rep["epsilon_in"] is not None) is entrada
    assert (rep["epsilon_out"] is not None) is salida
    if entrada:
        assert rep["epsilon_in"] == config.ROL_EPSILON_IN["supervisor"]
    if salida:
        assert rep["epsilon_out"] == config.ROL_EPSILON_OUT["supervisor"]


def test_evaluator_ninguna_es_sin_ruido(monkeypatch):
    """'ninguna' no añade ruido: la salida iguala exactamente la del modelo."""
    import evaluator as ev
    monkeypatch.setattr(ev.model_client, "predict", lambda feats: dict(_MODELO))
    rep = ev.batch_evaluator.evaluate([dict(_TX)], mode="governed", rol="analista", capas="ninguna")
    assert rep["noise_metrics"]["fraud_probability"]["mae"] == 0.0


# ---------------------------------------------------------------------------
# Parte B: la auditoría de Nivel 3 se niega a auditar el Gaussiano
# ---------------------------------------------------------------------------

def test_auditoria_rechaza_gaussiano():
    from validacion import distinguibilidad
    with pytest.raises(ValueError):
        distinguibilidad.auditar_capas_por_rol(
            {"analista": {"eps_in": 1.0, "eps_out": 0.5}},
            T_entrada=50, T_salida=50, alpha=0.01, seed=1,
            mecanismo="gaussian",
        )


def test_sin_potencia_no_reporta_eps_lb_cero():
    """Entrada del analista: ε_f ≈ 0.067, el T no la resuelve → 'sin potencia', no 0."""
    from validacion import distinguibilidad
    res = distinguibilidad.auditar_capas_por_rol(
        {"analista": {"eps_in": config.ROL_EPSILON_IN["analista"],
                      "eps_out": config.ROL_EPSILON_OUT["analista"]}},
        T_entrada=2000, T_salida=2000, alpha=0.01, seed=1,
    )
    entrada = next(f for f in res["filas"]
                   if f.get("rol") == "analista" and f.get("capa_experimento") == "solo_entrada")
    assert entrada["veredicto"] == distinguibilidad.SIN_POTENCIA
    assert entrada["sin_potencia"] is True
