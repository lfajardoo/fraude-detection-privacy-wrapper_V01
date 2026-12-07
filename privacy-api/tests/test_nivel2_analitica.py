"""Nivel 2: fórmulas cerradas y su contraste con Monte Carlo sobre la capa real."""

import csv
import math
from unittest import mock

import numpy as np
import pytest

import config
from validacion import analitica, run_validacion
from validacion.mecanismo import N_FEATURES, construir_capa_entrada, registro_base

SEED = 7


def test_escalas_valores_conocidos():
    assert analitica.escala_entrada(1.0) == pytest.approx(150.0)
    assert analitica.escala_entrada(15.0) == pytest.approx(10.0)
    assert analitica.escala_salida(2.0) == pytest.approx(0.5)
    assert analitica.escala_salida(0.5) == pytest.approx(2.0)
    # Amount: Δ = 25 000
    assert analitica.escala_entrada(1.0, delta=25000.0) == pytest.approx(375000.0)


@pytest.mark.parametrize("f", [analitica.escala_entrada, analitica.escala_salida])
def test_escalas_rechazan_eps_no_positivo(f):
    with pytest.raises(ValueError):
        f(0.0)


def test_garantia_por_consulta():
    # vecindad "registro": cambia todo el registro → ε_in; min con ε_out
    assert analitica.garantia_por_consulta(1.0, 2.0) == 1.0
    assert analitica.garantia_por_consulta(45.0, 2.0) == 2.0
    # vecindad "una_feature": ε_in / n
    assert analitica.garantia_por_consulta(15.0, 2.0, vecindad="una_feature") == pytest.approx(1.0)
    assert analitica.garantia_por_consulta(45.0, 2.0, vecindad="una_feature") == pytest.approx(2.0)
    # dos salidas publicadas (probabilidad + confianza): el lado de salida compone
    assert analitica.garantia_por_consulta(45.0, 2.0, n_salidas=2) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        analitica.garantia_por_consulta(1.0, 1.0, vecindad="otra")


@pytest.mark.parametrize("n_salidas", [0, -1])
def test_garantia_por_consulta_rechaza_n_salidas_menor_a_1(n_salidas):
    # n_salidas=0 daría min(ε_in, 0·ε_out) = 0: una garantía nula falsa
    with pytest.raises(ValueError):
        analitica.garantia_por_consulta(1.0, 1.0, n_salidas=n_salidas)


def test_tabla_garantias_una_fila_por_rol_con_dos_salidas():
    res = run_validacion.ejecutar_nivel2("V4", (1.0, 15.0, 45.0), (0.5, 1.0, 2.0))
    assert res["n_salidas"] == 2
    assert [f["rol"] for f in res["garantias"]] == list(config.ROL_EPSILON_OUT)
    for f in res["garantias"]:
        eps_in, eps_out = config.ROL_EPSILON_IN[f["rol"]], config.ROL_EPSILON_OUT[f["rol"]]
        assert set(f) == {"rol", "eps_in", "eps_out", "garantia_registro", "garantia_una_feature"}
        assert (f["eps_in"], f["eps_out"]) == (eps_in, eps_out)
        # n_sal = 2 (con n_sal = 1 el lado de salida sería ε_out, no 2·ε_out)
        assert f["garantia_registro"] == pytest.approx(min(eps_in, 2 * eps_out))
        assert f["garantia_una_feature"] == pytest.approx(min(eps_in / N_FEATURES, 2 * eps_out))


def test_tabla_garantias_no_depende_de_los_barridos():
    base = run_validacion.ejecutar_nivel2("V4", (1.0, 15.0, 45.0), (0.5, 1.0, 2.0))["garantias"]
    otro = run_validacion.ejecutar_nivel2("V4", (7.0,), (3.0,))["garantias"]
    assert base == otro


def test_tabla_garantias_aborta_con_menos_de_dos_salidas_sin_escribir(tmp_path):
    with mock.patch.object(config, "N_SALIDAS", 1):
        with pytest.raises(ValueError, match="al menos 2 salidas"):
            run_validacion.ejecutar_nivel2("V4", (1.0,), (0.5,))
        with pytest.raises(ValueError, match="al menos 2 salidas"):
            run_validacion.main(["--nivel", "2", "--out", str(tmp_path)])
    assert not (tmp_path / "nivel2_garantias.csv").exists()


def test_cli_escribe_csv_de_garantias_por_rol(tmp_path):
    assert run_validacion.main(["--nivel", "2", "--out", str(tmp_path)]) == 0
    with (tmp_path / "nivel2_garantias.csv").open(newline="", encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    assert [f["rol"] for f in filas] == list(config.ROL_EPSILON_OUT)
    assert list(filas[0]) == ["rol", "eps_in", "eps_out", "garantia_registro", "garantia_una_feature"]


def test_composicion_basica():
    assert analitica.composicion_basica(0.5, 10) == pytest.approx(5.0)


def test_atenuacion_valor_conocido():
    a = analitica.atenuacion(0.0, 150.0)
    assert a == pytest.approx(0.033, abs=5e-4)
    assert a == pytest.approx(1.0 - math.exp(-5.0 / 150.0))
    assert analitica.consultas_necesarias(a) == pytest.approx(1.0 / a**2)
    assert math.isinf(analitica.consultas_necesarias(0.0))


def test_atenuacion_simetrica_y_acotada():
    assert analitica.atenuacion(2.0, 10.0) == pytest.approx(analitica.atenuacion(-2.0, 10.0))
    assert 0.0 < analitica.atenuacion(5.0, 1.0) < analitica.atenuacion(0.0, 1.0) <= 1.0


@pytest.mark.parametrize("eps_in,v,n", [(30.0, 0.0, 6000), (15.0, 4.0, 6000), (1.0, 0.0, 20000)])
def test_atenuacion_vs_monte_carlo_capa_real(eps_in, v, n):
    """Pendiente de E[salida] respecto a la entrada, medida en la capa real.

    Números aleatorios comunes (misma semilla en ambas capas) => el ruido es
    idéntico en v+h y v−h, y la diferencia de salidas vale 2h solo cuando
    ninguno de los dos se recorta: la media es la pendiente. Error estándar
    ≈ √(a(1−a)/n); tolerancia 5·EE más el sesgo de h finito (h/b·a).
    """
    h = 0.5
    b = analitica.escala_entrada(eps_in)
    a_teorico = analitica.atenuacion(v, b)
    capa_hi, capa_lo = construir_capa_entrada(SEED), construir_capa_entrada(SEED)
    base = registro_base()
    dif = np.array([
        capa_hi.apply({**base, "V4": v + h}, eps_in)["V4"]
        - capa_lo.apply({**base, "V4": v - h}, eps_in)["V4"]
        for _ in range(n)
    ])
    a_mc = dif.mean() / (2.0 * h)
    tol = 5.0 * math.sqrt(a_teorico * (1.0 - a_teorico) / n) + h / b * a_teorico
    assert abs(a_mc - a_teorico) < tol, (a_mc, a_teorico, tol)
