"""Parte B: comparar la protección de cada capa por separado, por rol.

Dos ejes medidos por separado (requieren diseños opuestos):

  PRIVACIDAD (ε_LB, Nivel 3): se audita cada capa AISLADA, con ruido controlado y
    sembrado y los controles existentes, por rol. No se audita a través del modelo
    (no sería reproducible). La entrada se compara contra ε_in(rol)/n (vecindad
    una_feature); la salida contra ε_out(rol). "ninguna" es control de potencia.
    Para "ambas" la privacidad de referencia es la garantía analítica del Nivel 2.

  UTILIDAD: muchas transacciones etiquetadas pasan por la cadena COMPLETA, en las
    cuatro configuraciones de capas y los dos roles, con las métricas existentes
    (error sobre la probabilidad y calidad de la decisión). "ninguna" es el techo.

Tabla final: una fila por rol y configuración que cruza ambos ejes, lista para
graficar privacidad frente a utilidad.

Solo modelo de fraude y mecanismo Laplace: el experimento se NIEGA a auditar el
Gaussiano (no está validado).

Uso (desde privacy-api/):

    python -m validacion.comparacion_capas --out results/comparacion_capas/ \\
        --T-entrada 50000 --T-salida 50000 --n-fraude 250 --n-legit 250 --feature V4

La utilidad requiere el modelo (modelo-python) corriendo; si no está, esa parte se
omite con un aviso y la privacidad se reporta igual.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import analitica, distinguibilidad
from .mecanismo import FEATURE_BOUNDS, N_FEATURES, PRIVACY_API_DIR

import config  # noqa: E402  (mecanismo.py ya dejó PRIVACY_API_DIR en sys.path)

REPO_ROOT = PRIVACY_API_DIR.parent
OUT_POR_DEFECTO = REPO_ROOT / "results" / "comparacion_capas"
DATASET_POR_DEFECTO = REPO_ROOT / "modelo-python" / "dataset" / "creditcard.csv"

CAPAS = ("ambas", "solo_entrada", "solo_salida", "ninguna")
MODEL_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 15)] + ["Amount"]


# --------------------------------------------------------------------------
# Roles ε (desde config, nunca escritos a mano)
# --------------------------------------------------------------------------

def roles_eps(epsilon_in: Optional[float] = None) -> Dict[str, Dict[str, float]]:
    """{rol: {"eps_in": ROL_EPSILON_IN[rol], "eps_out": ROL_EPSILON_OUT[rol]}}.

    `epsilon_in` (--epsilon-in) sustituye ε_in de todos los roles SOLO en esta corrida;
    la configuración por rol no se toca.
    """
    return {
        rol: {"eps_in": config.ROL_EPSILON_IN[rol] if epsilon_in is None else epsilon_in,
              "eps_out": config.ROL_EPSILON_OUT[rol]}
        for rol in config.ROL_EPSILON_OUT
    }


# --------------------------------------------------------------------------
# Utilidad: carga de dataset etiquetado y corrida por (rol, capas)
# --------------------------------------------------------------------------

def cargar_etiquetadas(
    ruta: Path, n_fraude: int, n_legit: int, seed: int
) -> List[Dict[str, float]]:
    """Muestra estratificada del creditcard.csv: n_fraude fraudes + n_legit legítimas.

    Solo las 16 features del modelo (Time, V1..V14, Amount) + label (de Class).
    """
    fraudes: List[Dict[str, float]] = []
    legit: List[Dict[str, float]] = []
    with ruta.open(newline="") as fh:
        for row in csv.DictReader(fh):
            registro = {f: float(row[f]) for f in MODEL_FEATURES}
            registro["label"] = int(float(row["Class"]))
            (fraudes if registro["label"] == 1 else legit).append(registro)
    rng = random.Random(seed)
    rng.shuffle(fraudes)
    rng.shuffle(legit)
    muestra = fraudes[:n_fraude] + legit[:n_legit]
    rng.shuffle(muestra)
    return muestra


def ejecutar_utilidad(
    etiquetadas: List[Dict[str, float]],
    roles: Sequence[str],
    mecanismo: str,
    threshold: float = 0.5,
    progreso=None,
    epsilon_in: Optional[float] = None,
) -> Dict[str, Dict[str, dict]]:
    """Corre batch_evaluator por (rol, capas) sobre la cadena completa.

    Devuelve {rol: {capas: reporte}}. Requiere el modelo corriendo.
    `epsilon_in`: None → ε_in del rol; un valor → ese ε_in para todos los roles.
    """
    from evaluator import batch_evaluator  # import perezoso: solo la utilidad usa el modelo

    log = progreso or (lambda _m: None)
    salida: Dict[str, Dict[str, dict]] = {}
    for rol in roles:
        salida[rol] = {}
        for capas in CAPAS:
            reporte = batch_evaluator.evaluate(
                labeled_transactions=etiquetadas,
                mode="governed",
                threshold=threshold,
                mechanism=mecanismo,
                rol=rol,
                capas=capas,
                epsilon_in=epsilon_in,
            )
            salida[rol][capas] = reporte
            nm = reporte["noise_metrics"]["fraud_probability"]
            cl = reporte["classification_with_dp"]
            log(f"[{rol}/{capas}] mae_p={nm['mae']:.4f} f1={cl['f1']:.3f} "
                f"informedness={cl['informedness']:.3f}")
    return salida


# --------------------------------------------------------------------------
# Tabla final: cruce privacidad × utilidad, una fila por (rol, capas)
# --------------------------------------------------------------------------

def _indice_privacidad(filas_auditoria: List[dict]) -> Dict[tuple, dict]:
    """{(rol, capa_experimento): fila} para las filas de resultado por rol."""
    return {
        (f.get("rol"), f.get("capa_experimento")): f
        for f in filas_auditoria
        if f.get("tipo") == "rol"
    }


def construir_tabla(
    priv: Optional[Dict],
    util: Optional[Dict[str, Dict[str, dict]]],
    roles: Sequence[str],
    epsilon_in: Optional[float] = None,
) -> List[dict]:
    """Una fila por (rol, capas) con el eje de privacidad y el de utilidad.

    Sin auditoría (`priv` None, --sin-privacidad) el eje de privacidad es solo la
    garantía analítica por consulta (vecindad registro) de cada configuración.
    """
    idx = _indice_privacidad(priv["filas"]) if priv is not None else {}
    re = roles_eps(epsilon_in)
    n_sal = config.N_SALIDAS
    filas: List[dict] = []
    for rol in roles:
        eps_in = re[rol]["eps_in"]
        eps_out = re[rol]["eps_out"]
        for capas in CAPAS:
            fila: dict = {"rol": rol, "capas": capas}

            # --- eje privacidad ---
            if capas == "ambas":
                fila["privacidad_tipo"] = "nivel2_analitica"
                fila["eps_teorico"] = min(eps_in, n_sal * eps_out)  # garantía registro
                fila["garantia_registro"] = analitica.garantia_por_consulta(
                    eps_in, eps_out, "registro", n_salidas=n_sal)
                fila["garantia_una_feature"] = analitica.garantia_por_consulta(
                    eps_in, eps_out, "una_feature", n_salidas=n_sal)
                fila["eps_lb"] = None
                fila["veredicto"] = "—"
            elif capas == "ninguna":
                fila["privacidad_tipo"] = "control_potencia"
                fila["eps_teorico"] = None
                fila["eps_lb"] = None
                fila["veredicto"] = "control (sin garantía)"
            elif priv is None:
                # Sin auditoría: garantía analítica de la capa sola (no hay min: la
                # otra capa está apagada). Entrada → ε_in; salida → N_SALIDAS·ε_out.
                fila["privacidad_tipo"] = "analitica"
                garantia = eps_in if capas == "solo_entrada" else n_sal * eps_out
                fila["eps_teorico"] = garantia
                fila["garantia_registro"] = garantia
                fila["eps_lb"] = None
                fila["veredicto"] = "no auditada"
            else:
                fila["privacidad_tipo"] = "eps_lb_nivel3"
                f_aud = idx.get((rol, capas))
                if f_aud is not None:
                    fila["eps_teorico"] = f_aud["eps_teorico"]
                    sin_pot = f_aud.get("veredicto") == distinguibilidad.SIN_POTENCIA
                    fila["eps_lb"] = None if sin_pot else f_aud["eps_lb"]
                    fila["resolucion"] = f_aud.get("resolucion")
                    fila["veredicto"] = f_aud["veredicto"]
                else:
                    fila["eps_teorico"] = None
                    fila["eps_lb"] = None
                    fila["veredicto"] = "n/d"

            # --- eje utilidad ---
            if util is not None:
                rep = util[rol][capas]
                fila["mae_prob"] = rep["noise_metrics"]["fraud_probability"]["mae"]
                fila["f1"] = rep["classification_with_dp"]["f1"]
                fila["informedness"] = rep["classification_with_dp"]["informedness"]
                fila["mcc"] = rep["classification_with_dp"]["mcc"]
                fila["retencion_f1"] = rep["utility_retention"]["f1"]
            filas.append(fila)
    return filas


# --------------------------------------------------------------------------
# Escritura e impresión
# --------------------------------------------------------------------------

def _limpiar(obj):
    if isinstance(obj, dict):
        return {k: _limpiar(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_limpiar(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _escribir_json(ruta: Path, datos: dict) -> None:
    ruta.write_text(json.dumps(_limpiar(datos), indent=2, ensure_ascii=False), encoding="utf-8")


def _escribir_csv(ruta: Path, filas: List[dict]) -> None:
    columnas: List[str] = []
    for fila in filas:
        for k in fila:
            if k not in columnas:
                columnas.append(k)
    with ruta.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columnas)
        w.writeheader()
        for fila in filas:
            w.writerow(_limpiar(fila))


def _fmt(v, nd=3):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def imprimir_tabla(filas: List[dict], con_utilidad: bool) -> str:
    cab = ["rol", "capas", "privacidad", "eps_teo", "eps_lb/garantía", "veredicto"]
    if con_utilidad:
        cab += ["mae_p", "f1", "informedness", "ret_f1"]
    rows = [cab]
    for f in filas:
        if f.get("garantia_registro") is not None:
            valor = _fmt(f.get("garantia_registro"))
        else:
            valor = _fmt(f.get("eps_lb"))
        r = [f["rol"], f["capas"], f["privacidad_tipo"], _fmt(f.get("eps_teorico")),
             valor, str(f.get("veredicto", ""))]
        if con_utilidad:
            r += [_fmt(f.get("mae_prob"), 4), _fmt(f.get("f1")),
                  _fmt(f.get("informedness")), _fmt(f.get("retencion_f1"))]
        rows.append(r)
    anchos = [max(len(r[i]) for r in rows) for i in range(len(cab))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, anchos)) for r in rows)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", default=str(OUT_POR_DEFECTO))
    p.add_argument("--mecanismo", default="laplace", help="solo 'laplace' (el Gaussiano se rechaza)")
    p.add_argument("--feature", default=None,
                   help="feature auditada (por defecto: V4 con uniforme; la de mayor β_j con beta_j)")
    p.add_argument("--T-entrada", type=int, default=50000, help="T de la auditoría de entrada (mayor que el habitual)")
    p.add_argument("--T-salida", type=int, default=50000, help="T de la auditoría de salida")
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--umbral-potencia", type=float, default=distinguibilidad.UMBRAL_POTENCIA)
    p.add_argument("--dataset", default=str(DATASET_POR_DEFECTO))
    p.add_argument("--n-fraude", type=int, default=250)
    p.add_argument("--n-legit", type=int, default=250)
    p.add_argument("--sin-utilidad", action="store_true", help="omite el eje de utilidad (no usa el modelo)")
    p.add_argument("--sin-privacidad", action="store_true",
                   help="omite la auditoría Nivel 3; la privacidad se reporta solo con la garantía analítica")
    p.add_argument("--epsilon-in", type=float, default=None,
                   help="LAB: ε_in (total del input shield) solo para esta corrida, para todos los "
                        "roles; no modifica ROL_EPSILON_IN. Requiere --sin-privacidad.")
    p.add_argument("--roles", nargs="+", default=None, choices=sorted(config.ROL_EPSILON_OUT),
                   help="roles a correr (por defecto: todos)")
    args = p.parse_args(argv)

    if args.sin_privacidad and args.sin_utilidad:
        p.error("--sin-privacidad y --sin-utilidad juntos no dejan nada que medir")
    if args.epsilon_in is not None:
        if not (math.isfinite(args.epsilon_in) and args.epsilon_in > 0):
            p.error("--epsilon-in debe ser > 0 y finito")
        # La auditoría compara contra ε_in de la tabla por rol: con otro ε_in sería engañosa.
        if not args.sin_privacidad:
            p.error("--epsilon-in solo se admite con --sin-privacidad")

    if args.feature is not None and args.feature not in FEATURE_BOUNDS:
        p.error(f"--feature debe estar en {sorted(FEATURE_BOUNDS)}")
    # Rechazo del Gaussiano: solo Laplace está validado.
    if args.mecanismo != distinguibilidad.MECANISMO_SOPORTADO:
        p.error(
            f"--mecanismo solo admite '{distinguibilidad.MECANISMO_SOPORTADO}'; "
            f"'{args.mecanismo}' no está validado y el experimento se niega a auditarlo."
        )

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    re = roles_eps(args.epsilon_in)
    roles = args.roles or list(re)
    re_sel = {r: re[r] for r in roles}
    inicio = time.perf_counter()

    # --- Eje privacidad (Nivel 3 por capa y rol) ---
    priv = None
    if not args.sin_privacidad:
        print("== Privacidad: auditoría por capa y rol (Nivel 3) ==")
        t_priv = time.perf_counter()
        priv = distinguibilidad.auditar_capas_por_rol(
            re_sel, args.T_entrada, args.T_salida, args.alpha, args.seed,
            feature=args.feature, mecanismo=args.mecanismo,
            umbral_potencia=args.umbral_potencia, progreso=print,
        )
        dur_entrada = sum(f["tiempo_s"] for f in priv["filas"] if f["capa"] == "entrada")
        priv["duracion_auditoria_entrada_s"] = round(dur_entrada, 1)
        _escribir_json(out / "privacidad_por_capa.json", priv)
        _escribir_csv(out / "privacidad_por_capa.csv", priv["filas"])
        print(f"(privacidad en {time.perf_counter() - t_priv:.1f} s; "
              f"auditoría de entrada ≈ {dur_entrada:.1f} s)")
    else:
        print("== Privacidad: auditoría omitida (--sin-privacidad); solo garantía analítica ==")

    # --- Eje utilidad (cadena completa por rol y capas) ---
    util = None
    if not args.sin_utilidad:
        print("\n== Utilidad: cadena completa por rol y configuración ==")
        try:
            etiquetadas = cargar_etiquetadas(Path(args.dataset), args.n_fraude, args.n_legit, args.seed)
            util = ejecutar_utilidad(etiquetadas, roles, args.mecanismo, progreso=print,
                                     epsilon_in=args.epsilon_in)
            _escribir_json(out / "utilidad_por_capa.json", util)
        except (ConnectionError, FileNotFoundError) as exc:
            print(f"[AVISO] utilidad omitida: {exc}")
            util = None
        except Exception as exc:  # p.ej. modelo caído → requests error
            print(f"[AVISO] utilidad omitida (¿modelo-python arriba?): {exc}")
            util = None

    # --- Tabla final cruzada ---
    tabla = construir_tabla(priv, util, roles, epsilon_in=args.epsilon_in)
    _escribir_csv(out / "tabla_comparacion.csv", tabla)
    _escribir_json(out / "tabla_comparacion.json", {
        "roles_eps": re_sel, "n_salidas": config.N_SALIDAS,
        "reparto": config.REPARTO_EPSILON_IN, "epsilon_in_corrida": args.epsilon_in,
        "feature": priv["feature"] if priv else None,
        "T_entrada": args.T_entrada if priv else None,
        "T_salida": args.T_salida if priv else None,
        "duracion_auditoria_entrada_s": priv["duracion_auditoria_entrada_s"] if priv else None,
        "n_fraude": args.n_fraude, "n_legit": args.n_legit, "seed": args.seed,
        "filas": tabla,
    })
    print("\n== Tabla comparativa (privacidad × utilidad) ==")
    print(imprimir_tabla(tabla, con_utilidad=util is not None))

    fallos = [f for f in priv["filas"] if f.get("control_ok") is False] if priv else []
    for f in fallos:
        print(f"[HALLAZGO] control {f['tipo']} ({f['capa']}): {f.get('control_detalle')}")

    print(f"\nResultados en {out} ({time.perf_counter() - inicio:.1f} s)")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
