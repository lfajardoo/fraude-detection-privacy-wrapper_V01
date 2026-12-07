"""CLI de validación: ejecuta los niveles 2 y/o 3 y escribe JSON/CSV.

Uso (desde privacy-api/):

    python -m validacion.run_validacion --nivel todos --T 2000 --alpha 0.01 \\
        --seed 1 --feature V4 --out results/validacion/

Con --baseline se añade la respuesta aleatorizada (diffprivlib) como punto de
comparación externo: auditoría con los mismos controles y tabla de utilidad.

Una ruta --out relativa se interpreta respecto a la raíz del repositorio.
Código de salida: 0 si todo es compatible y los controles se comportan como se
espera; 1 si hay VIOLACIÓN o un control falla (hallazgo, no se ajusta el test).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import analitica, distinguibilidad
from .mecanismo import FEATURE_BOUNDS, N_FEATURES, PRIVACY_API_DIR

import config  # noqa: E402  (.mecanismo ya dejó PRIVACY_API_DIR en sys.path)

REPO_ROOT = PRIVACY_API_DIR.parent
OUT_POR_DEFECTO = REPO_ROOT / "results" / "validacion"


# --------------------------------------------------------------------------
# Nivel 2
# --------------------------------------------------------------------------

def ejecutar_nivel2(
    feature: str,
    eps_in_barrido: Sequence[float],
    eps_out_barrido: Sequence[float],
    k_consultas: int = 100,
) -> Dict:
    """Escalas analíticas (barridos) y tabla de garantías por rol.

    Las `escalas` siguen usando los barridos `eps_in_barrido` / `eps_out_barrido`.
    La tabla `garantias` NO: tiene una fila por rol, con los ε de config
    (ROL_EPSILON_IN / ROL_EPSILON_OUT) y n_salidas = config.N_SALIDAS, que es lo que
    el sistema desplegado publica (fraud_probability + confidence_score).
    """
    n_salidas = config.N_SALIDAS
    if n_salidas < 2:
        raise ValueError(
            "La tabla de garantías del Nivel 2 debe generarse con al menos 2 salidas "
            f"publicadas; N_SALIDAS={n_salidas}"
        )
    low, high = FEATURE_BOUNDS[feature]
    delta = high - low
    v = 0.5 * (low + high)
    escalas: List[Dict] = []
    for eps_in in eps_in_barrido:
        b = analitica.escala_entrada(eps_in, delta=delta, n=N_FEATURES)
        a = analitica.atenuacion(v, b, low, high)
        escalas.append({
            "capa": "entrada", "feature": feature, "eps": eps_in,
            "eps_por_feature": analitica.eps_por_feature(eps_in, N_FEATURES),
            "delta": delta, "b": b, "v_referencia": v, "atenuacion": a,
            "consultas_necesarias": analitica.consultas_necesarias(a),
            f"composicion_{k_consultas}_consultas": analitica.composicion_basica(eps_in, k_consultas),
        })
    for eps_out in eps_out_barrido:
        escalas.append({
            "capa": "salida", "feature": None, "eps": eps_out, "eps_por_feature": None,
            "delta": analitica.DELTA_SALIDA, "b": analitica.escala_salida(eps_out),
            "v_referencia": None, "atenuacion": None, "consultas_necesarias": None,
            f"composicion_{k_consultas}_consultas": analitica.composicion_basica(eps_out, k_consultas),
        })
    garantias = [
        {
            "rol": rol,
            "eps_in": config.ROL_EPSILON_IN[rol],
            "eps_out": config.ROL_EPSILON_OUT[rol],
            "garantia_registro": analitica.garantia_por_consulta(
                config.ROL_EPSILON_IN[rol], config.ROL_EPSILON_OUT[rol],
                "registro", n_salidas=n_salidas,
            ),
            "garantia_una_feature": analitica.garantia_por_consulta(
                config.ROL_EPSILON_IN[rol], config.ROL_EPSILON_OUT[rol],
                "una_feature", n_salidas=n_salidas,
            ),
        }
        for rol in config.ROL_EPSILON_OUT
    ]
    return {
        "escalas": escalas, "garantias": garantias,
        "k_consultas": k_consultas, "n_salidas": n_salidas,
    }


# --------------------------------------------------------------------------
# Escritura
# --------------------------------------------------------------------------

def _limpiar(obj):
    """Convierte numpy/inf/nan a tipos JSON válidos (inf/nan → None)."""
    if isinstance(obj, dict):
        return {k: _limpiar(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_limpiar(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _escribir_json(ruta: Path, datos: Dict) -> None:
    ruta.write_text(json.dumps(_limpiar(datos), indent=2, ensure_ascii=False), encoding="utf-8")


def _escribir_csv(ruta: Path, filas: List[Dict]) -> None:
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


def _tabla(filas: List[Dict]) -> str:
    cab = ["capa", "tipo", "eps_teo", "p0_hat", "p1_hat", "eps_lb", "techo", "veredicto", "control", "t(s)"]
    rows = [cab]
    for f in filas:
        rows.append([
            f["capa"], f["tipo"], f"{f['eps_teorico']:.3g}", f"{f['p0_hat']:.4f}",
            f"{f['p1_hat']:.4f}", f"{f['eps_lb']:.3f}", f"{f['techo']:.3f}",
            f["veredicto"], {True: "OK", False: "HALLAZGO", None: "-"}[f.get("control_ok")],
            f"{f['tiempo_s']:.2f}",
        ])
    anchos = [max(len(r[i]) for r in rows) for i in range(len(cab))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, anchos)) for r in rows)


def _tabla_comparacion(filas: List[Dict]) -> str:
    cab = ["eps", "rr_acierto", "out_acierto", "out_peor_p", "in_b/rango",
           "rr_eps_lb", "out_eps_lb", "in_eps_lb", "rr_ajuste", "out_ajuste"]
    rows = [cab]
    for f in filas:
        rows.append([
            f"{f['epsilon']:g}", f"{f['rr_prob_acierto']:.3f}", f"{f['wrapper_out_prob_acierto']:.3f}",
            f"{f['wrapper_out_prob_acierto_peor_p']:.3f}", f"{f['wrapper_in_b_relativo']:.3g}",
            f"{f['rr_eps_lb']:.3f}", f"{f['wrapper_eps_lb']:.3f}", f"{f['wrapper_in_eps_lb']:.3f}",
            f"{f['rr_ajuste']:.2f}", f"{f['wrapper_ajuste']:.2f}",
        ])
    anchos = [max(len(r[i]) for r in rows) for i in range(len(cab))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, anchos)) for r in rows)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def _lista(texto: str) -> List[float]:
    return [float(x) for x in texto.split(",") if x.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nivel", choices=["2", "3", "todos"], default="todos")
    p.add_argument("--T", type=int, default=2000, help="consultas por entrada vecina")
    p.add_argument("--alpha", type=float, default=0.01, help="nivel global (se reparte α/2 por proporción)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--feature", default="V4", help="feature auditada (clave de FEATURE_BOUNDS)")
    p.add_argument("--out", default=str(OUT_POR_DEFECTO))
    p.add_argument("--eps-in", type=_lista, default=list(distinguibilidad.BARRIDO_EPS_IN),
                   help="barrido de ε_in total para las escalas del Nivel 2 y el Nivel 3, separado por comas "
                        "(la tabla de garantías usa los ε por rol de config, no este barrido)")
    p.add_argument("--eps-out", type=_lista, default=list(distinguibilidad.BARRIDO_EPS_OUT),
                   help="barrido de ε_out para las escalas del Nivel 2 y el Nivel 3, separado por comas "
                        "(la tabla de garantías usa los ε por rol de config, no este barrido)")
    p.add_argument("--baseline", action="store_true",
                   help="incluye la respuesta aleatorizada (diffprivlib) como baseline externo")
    p.add_argument("--eps-rr", type=_lista, default=None,
                   help="barrido de ε del baseline, separado por comas (defecto 0.5,1,2,3)")
    p.add_argument("--e2e-url", default=None,
                   help="opcional: URL de privacy-api (mode=legacy) para una corrida extremo a extremo")
    p.add_argument("--e2e-eps-in", type=float, default=45.0)
    p.add_argument("--e2e-eps-out", type=float, default=2.0)
    args = p.parse_args(argv)

    if args.feature not in FEATURE_BOUNDS:
        p.error(f"--feature debe estar en {sorted(FEATURE_BOUNDS)}")
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    inicio = time.perf_counter()
    exit_code = 0
    n3 = None
    meta = {"T": args.T, "alpha": args.alpha, "seed": args.seed, "feature": args.feature}

    if args.nivel in ("2", "todos"):
        n2 = ejecutar_nivel2(args.feature, args.eps_in, args.eps_out)
        _escribir_json(out / "nivel2_analitica.json", {**meta, **n2})
        _escribir_csv(out / "nivel2_analitica.csv", n2["escalas"])
        _escribir_csv(out / "nivel2_garantias.csv", n2["garantias"])
        print("== Nivel 2: escalas analíticas ==")
        for e in n2["escalas"]:
            a = "" if e["atenuacion"] is None else f"  a={e['atenuacion']:.4f}"
            print(f"  {e['capa']:<8} eps={e['eps']:<6g} b={e['b']:<10.4g}{a}")
        print(f"\n== Nivel 2: garantía por consulta por rol (n_sal={n2['n_salidas']}) ==")
        for g in n2["garantias"]:
            print(f"  {g['rol']:<10} eps_in={g['eps_in']:<5g} eps_out={g['eps_out']:<5g} "
                  f"registro={g['garantia_registro']:<8.4g} una_feature={g['garantia_una_feature']:.4g}")

    if args.nivel in ("3", "todos"):
        n3 = distinguibilidad.ejecutar_auditoria(
            args.T, args.alpha, args.seed, args.feature, args.eps_in, args.eps_out,
            progreso=None,
        )
        filas = n3["filas"]
        if args.e2e_url:
            filas.append(distinguibilidad.auditar_e2e(
                args.e2e_url, args.feature, args.e2e_eps_in, args.e2e_eps_out,
                args.T, args.alpha, args.seed,
            ))
        _escribir_json(out / "nivel3_distinguibilidad.json", {**n3, "filas": filas})
        _escribir_csv(out / "nivel3_distinguibilidad.csv", filas)
        print(f"\n== Nivel 3: distinguibilidad (T={args.T}, alpha={args.alpha}, "
              f"techo eps_lb={n3['techo']:.3f}) ==")
        print(_tabla(filas))
        violaciones = [f for f in filas if f["tipo"] in ("barrido", "e2e") and f["veredicto"] == distinguibilidad.VIOLACION]
        fallos = [f for f in filas if f.get("control_ok") is False]
        if violaciones:
            print(f"\n[HALLAZGO] {len(violaciones)} auditoría(s) con VIOLACIÓN: el mecanismo supera su ε teórico.")
        for f in fallos:
            print(f"[HALLAZGO] control {f['tipo']} ({f['capa']}, eps={f['eps_param']}): {f['control_detalle']}")
        if violaciones or fallos:
            exit_code = 1

    if args.baseline:
        from . import baseline_rr  # import perezoso: diffprivlib solo se exige con --baseline

        eps_rr = args.eps_rr or list(baseline_rr.BARRIDO_EPS_RR)
        rr = baseline_rr.ejecutar_auditoria_rr(args.T, args.alpha, args.seed, eps_rr)
        comp = baseline_rr.comparacion_utilidad(eps_rr, args.T, args.alpha, args.seed, rr["filas"])
        _escribir_json(out / "baseline_rr.json", {**meta, **rr, "comparacion": comp})
        _escribir_csv(out / "baseline_rr.csv", rr["filas"])
        baseline_rr.escribir_comparacion_csv(out / "baseline_comparacion.csv", comp)
        print(f"\n== Baseline: respuesta aleatorizada (T={args.T}, alpha={args.alpha}, "
              f"techo eps_lb={rr['techo']:.3f}) ==")
        print(_tabla(rr["filas"]))
        print("\n== Comparación a igual epsilon nominal (utilidad y fuga medida) ==")
        print(_tabla_comparacion(comp))
        barrido_rr = [f for f in rr["filas"] if f["tipo"] == "barrido"]
        print(f"\nCalibración: ε_LB/ε del baseline = "
              f"{min(map(baseline_rr.ajuste, barrido_rr)):.2f}–{max(map(baseline_rr.ajuste, barrido_rr)):.2f}")
        if n3 is not None:
            for capa in ("salida", "entrada"):
                af = [baseline_rr.ajuste(f) for f in n3["filas"]
                      if f["capa"] == capa and f["tipo"] == "barrido"]
                print(f"             ε_LB/ε capa de {capa} del wrapper = {min(af):.2f}–{max(af):.2f}")
        rr_viol = [f for f in barrido_rr if f["veredicto"] == distinguibilidad.VIOLACION]
        rr_fallos = [f for f in rr["filas"] if f.get("control_ok") is False]
        if rr_viol:
            print(f"[HALLAZGO] {len(rr_viol)} auditoría(s) del baseline con VIOLACIÓN.")
        for f in rr_fallos:
            print(f"[HALLAZGO] control {f['tipo']} (baseline, eps={f['eps_param']}): {f['control_detalle']}")
        if rr_viol or rr_fallos:
            exit_code = 1

    print(f"\nResultados en {out} ({time.perf_counter() - inicio:.1f} s)")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
