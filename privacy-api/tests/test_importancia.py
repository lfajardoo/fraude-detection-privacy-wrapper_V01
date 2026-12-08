"""Conjunto de importancia (β_j, offline): reproducibilidad, disjunción con el fit
y validación de la config de importancia por permutación.
"""

import pytest

import config
from validacion import generar_conjunto_importancia as gen


@pytest.fixture(scope="module")
def df_fuente():
    pd = pytest.importorskip("pandas")
    if not gen.DATASET_FUENTE.exists():
        pytest.skip("creditcard.csv no disponible (está ignorado por git)")
    return pd.read_csv(gen.DATASET_FUENTE)


def test_generar_conjunto_es_determinista(tmp_path, df_fuente):
    a = gen.generar(tmp_path / "a.csv")
    b = gen.generar(tmp_path / "b.csv")
    assert a.read_bytes() == b.read_bytes()


def test_conjunto_disjunto_del_fit_y_con_fraudes(tmp_path, df_fuente):
    pd = pytest.importorskip("pandas")
    idx_train, _ = gen.particiones(df_fuente)
    conjunto = pd.read_csv(gen.generar(tmp_path / "conjunto.csv"))
    assert set(conjunto["fila_origen"]).isdisjoint(set(idx_train))
    assert conjunto["Class"].sum() > 0


def test_repartir_beta_suma_1_y_respeta_piso():
    from validacion.calcular_beta_j import repartir_beta

    imp = {"a": 0.5, "b": 0.3, "c": -0.1, "d": 0.0}
    beta = repartir_beta(imp, piso=0.1)
    assert sum(beta.values()) == pytest.approx(1.0)
    assert min(beta.values()) >= 0.1 - 1e-12
    assert beta["a"] > beta["b"] > beta["c"]


def test_repartir_beta_importancias_nulas_da_uniforme():
    from validacion.calcular_beta_j import repartir_beta

    beta = repartir_beta({"a": 0.0, "b": -1.0}, piso=0.0)
    assert beta == pytest.approx({"a": 0.5, "b": 0.5})


def test_validacion_piso_inalcanzable_lanza_valueerror(monkeypatch):
    monkeypatch.setattr(config, "IMPORTANCIA_PISO_BETA", 0.1)  # 15 * 0.1 > 1
    with pytest.raises(ValueError, match="PISO_BETA"):
        config.validate_importancia_config()


def test_config_importancia_incoherente_lanza_valueerror(monkeypatch):
    monkeypatch.setattr(config, "IMPORTANCIA_METRICA", {})
    with pytest.raises(ValueError, match="fraude"):
        config.validate_importancia_config()


def test_config_importancia_metrica_no_permitida_lanza_valueerror(monkeypatch):
    monkeypatch.setitem(config.IMPORTANCIA_METRICA, "fraude", "accuracy")
    with pytest.raises(ValueError, match="no está permitida"):
        config.validate_importancia_config()


def _json_beta(tmp_path, mutar=None):
    import json

    datos = json.loads(config.BETA_J_FRAUDE.read_text(encoding="utf-8"))
    if mutar:
        mutar(datos)
    ruta = tmp_path / "beta.json"
    ruta.write_text(json.dumps(datos), encoding="utf-8")
    return ruta


def test_reparto_epsilon_in_invalido_lanza_valueerror(monkeypatch):
    monkeypatch.setattr(config, "REPARTO_EPSILON_IN", "top_k")
    with pytest.raises(ValueError, match="REPARTO_EPSILON_IN"):
        config.validate_reparto_epsilon_in()


def test_beta_j_piso_distinto_al_congelado_lanza_mensaje_explicito(tmp_path):
    from reparto_epsilon import cargar_pesos_beta_j

    ruta = _json_beta(tmp_path)
    with pytest.raises(ValueError, match="NO coincide.*calcular_beta_j") as exc:
        cargar_pesos_beta_j(ruta=ruta, piso=0.05)
    assert "0.05" in str(exc.value) and "0.02" in str(exc.value)


def test_beta_j_feature_faltante_lanza_valueerror(tmp_path):
    from reparto_epsilon import cargar_pesos_beta_j

    ruta = _json_beta(tmp_path, lambda d: d["beta_j"].pop("V4"))
    with pytest.raises(ValueError, match="Faltan: \\['V4'\\]"):
        cargar_pesos_beta_j(ruta=ruta, piso=config.IMPORTANCIA_PISO_BETA)


def test_beta_j_suma_distinta_de_1_lanza_valueerror(tmp_path):
    from reparto_epsilon import cargar_pesos_beta_j

    ruta = _json_beta(tmp_path, lambda d: d["beta_j"].update(V4=0.5))
    with pytest.raises(ValueError, match="suma de β_j"):
        cargar_pesos_beta_j(ruta=ruta, piso=config.IMPORTANCIA_PISO_BETA)


def test_beta_j_archivo_inexistente_lanza_valueerror(tmp_path):
    from reparto_epsilon import cargar_pesos_beta_j

    with pytest.raises(ValueError, match="no existe"):
        cargar_pesos_beta_j(ruta=tmp_path / "no.json", piso=config.IMPORTANCIA_PISO_BETA)


def test_apply_with_detail_pesos_reparten_epsilon_in_y_uniforme_no_cambia():
    from input_privacy_layer import InputPrivacyLayer, FEATURE_BOUNDS

    feats = {f: 0.0 for f in FEATURE_BOUNDS}
    feats["Time"] = 0.0
    capa = InputPrivacyLayer(seed=1)
    _, det_uni = capa.apply_with_detail(feats, epsilon_in=15.0)
    assert all(d["epsilon_used"] == pytest.approx(1.0) for d in det_uni)

    pesos = {f: 1.0 for f in FEATURE_BOUNDS}
    pesos["V4"] = 4.0
    _, det = InputPrivacyLayer(seed=1).apply_with_detail(feats, epsilon_in=15.0, pesos=pesos)
    eps = {d["feature"]: d["epsilon_used"] for d in det}
    assert sum(eps.values()) == pytest.approx(15.0)
    assert eps["V4"] == pytest.approx(4.0 * eps["V1"])


def test_feature_auditada_por_defecto_es_la_de_mayor_beta(monkeypatch):
    from validacion.distinguibilidad import feature_auditada_por_defecto

    monkeypatch.setattr(config, "REPARTO_EPSILON_IN", "uniforme")
    assert feature_auditada_por_defecto() == "V4"
    monkeypatch.setattr(config, "REPARTO_EPSILON_IN", "beta_j")
    assert feature_auditada_por_defecto() == "V4"  # β_j máximo en beta_j_fraude.json


def test_auditar_entrada_beta_usa_beta_en_cota_y_en_ruido(monkeypatch):
    """Con eps_feature=β·ε_in, la cota teórica Y el ε del muestreo usan β·ε_in."""
    from validacion import distinguibilidad as D

    capturado = {}
    real = D.muestrear_entrada

    def espia(feature, eps_in, T, seed, factor_escala=1.0):
        capturado["eps_in"] = eps_in
        return real(feature, eps_in, T, seed, factor_escala)

    monkeypatch.setattr(D, "muestrear_entrada", espia)

    # Uniforme (eps_feature=None): muestreo recibe ε_in; cota = ε_in/n.
    fila_u = D.auditar_entrada("V4", 15.0, T=100, alpha=0.05, seed=1)
    assert capturado["eps_in"] == 15.0
    assert fila_u["eps_teorico"] == pytest.approx(15.0 / D.N_FEATURES)

    # β_j: muestreo recibe N·β·ε_in (para que la feature reciba β·ε_in); cota = β·ε_in.
    beta = 0.289
    fila_b = D.auditar_entrada("V4", 15.0, T=100, alpha=0.05, seed=1, eps_feature=beta * 15.0)
    assert capturado["eps_in"] == pytest.approx(D.N_FEATURES * beta * 15.0)
    assert fila_b["eps_teorico"] == pytest.approx(beta * 15.0)


def test_auditar_capas_por_rol_entrada_usa_beta_en_modo_beta_j(monkeypatch):
    """La fila de entrada toma ε_teórico = β_V4·ε_in (no ε_in/n) con reparto β_j."""
    import json
    from validacion import distinguibilidad as D

    beta_v4 = json.loads(config.BETA_J_FRAUDE.read_text(encoding="utf-8"))["beta_j"]["V4"]
    roles = {"analista": {"eps_in": 1.0, "eps_out": 0.5}}

    monkeypatch.setattr(config, "REPARTO_EPSILON_IN", "uniforme")
    uni = D.auditar_capas_por_rol(roles, T_entrada=60, T_salida=60, alpha=0.05, seed=1)
    fila_u = next(f for f in uni["filas"] if f["capa"] == "entrada" and f.get("rol") == "analista")
    assert fila_u["eps_teorico"] == pytest.approx(1.0 / D.N_FEATURES)

    monkeypatch.setattr(config, "REPARTO_EPSILON_IN", "beta_j")
    bej = D.auditar_capas_por_rol(roles, T_entrada=60, T_salida=60, alpha=0.05, seed=1)
    fila_b = next(f for f in bej["filas"] if f["capa"] == "entrada" and f.get("rol") == "analista")
    assert fila_b["eps_teorico"] == pytest.approx(beta_v4 * 1.0)
