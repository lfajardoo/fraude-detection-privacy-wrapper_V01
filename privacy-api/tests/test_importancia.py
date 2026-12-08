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


def test_config_importancia_incoherente_lanza_valueerror(monkeypatch):
    monkeypatch.setattr(config, "IMPORTANCIA_METRICA", {})
    with pytest.raises(ValueError, match="fraude"):
        config.validate_importancia_config()


def test_config_importancia_metrica_no_permitida_lanza_valueerror(monkeypatch):
    monkeypatch.setitem(config.IMPORTANCIA_METRICA, "fraude", "accuracy")
    with pytest.raises(ValueError, match="no está permitida"):
        config.validate_importancia_config()
