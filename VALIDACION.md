# Validación del privacy wrapper

Se valida el **privacy wrapper** (`privacy-api/`), no el modelo de fraude. La validación mide
directamente la propiedad que importa —*¿entradas vecinas son distinguibles a la salida?*— en
tres niveles; los dos primeros no dependen del modelo ni de la API.

> **Principio rector** (NIST SP 800-226 §2.7; Jagielski et al., 2020):
> *lo analítico prueba, lo empírico solo refuta.* El Nivel 2 da la garantía (cota superior de ε);
> el Nivel 3 da una cota inferior empírica que debe ser compatible con ella.

## Qué valida cada nivel

| Nivel | Qué es | Dónde | Coste |
|---|---|---|---|
| 1 | Tests del mecanismo: escala del ruido, masa en los límites (segundo recorte), reparto de ε, Time sin ruido, entradas patológicas, salida en rango | `privacy-api/tests/test_nivel1_mecanismo.py` | segundos |
| 2 | Predicción analítica: escalas `b`, garantía por consulta, composición, atenuación y coste del atacante; contraste con Monte Carlo sobre la capa real | `privacy-api/validacion/analitica.py`, `tests/test_nivel2_analitica.py` | segundos |
| 3 | Auditoría empírica de distinguibilidad: cota inferior ε_LB con Clopper-Pearson, más tres controles | `privacy-api/validacion/distinguibilidad.py` | ~5 s (T=2000) |

Las capas bajo prueba **pueden modificarse** cuando el desarrollo lo requiera (p. ej. nuevos
modelos, selectores o correcciones de contrato de privacidad). La decisión operativa de cuánto
ruido aplicar vive, como siempre, **dentro** del wrapper (el governor/selector elige `ε`;
`privacy_layer.py` e `input_privacy_layer.py` lo aplican). Dos reglas al modificar una capa:

1. La **instrumentación de la validación** —no el ε de producción— se sigue haciendo **desde
   fuera** de las capas, con los context managers de `validacion/mecanismo.py`. Esa
   instrumentación (fijar semilla, observar el ruido antes del segundo recorte, inyectar una
   escala errónea b/2 para comprobar potencia) sustituye temporalmente `np.random.laplace` /
   `capa._noise` y siempre restaura el original. No se reemplazan esos puntos de enganche por
   lógica equivalente dentro de la capa: si para instrumentar el test se modificara la capa, se
   dejaría de validar la capa real de producción.
2. Tras cualquier cambio en una capa hay que **re-ejecutar los tres niveles** y regenerar los
   CSV afectados antes de reportar resultados.

### Definiciones usadas

- **Input shield:** `scale = Δ·n/ε_in` (Δ = ancho del rango: 10 para V1…V14, 25 000 para Amount;
  n = 15 features en `FEATURE_BOUNDS`; Time no se perturba). Orden: recorte → ruido → recorte.
- **Output shield:** `scale = 1/ε_out` (Δ = 1), recorte a [0, 1].
- **Vecindad** (`analitica.garantia_por_consulta`):
  - `"registro"` (por defecto): los vecinos pueden diferir en *todas* las features → ε_entrada = ε_in.
  - `"una_feature"`: difieren en una sola feature → ε_entrada = ε_in / n.
  - Garantía por consulta = `min(ε_entrada, n_salidas·ε_out)`. Si se publican a la vez
    `fraud_probability` y `confidence_score` con ruido independiente, el lado de salida compone
    (`n_salidas=2`); la cota `ε_entrada` no se ve afectada (post-procesamiento).
- **Composición básica** de k consultas: `k·ε`. El wrapper **no acumula presupuesto** hoy.

**ε por rol (`mode=governed`).** ε_in y ε_out dependen SOLO del rol de la petición (información
pública), nunca de la transacción, sus features ni la predicción: los fijan `select_epsilon_in` /
`select_epsilon_out` desde `config.ROL_EPSILON_IN` / `ROL_EPSILON_OUT`. El rol **no está
autenticado** (simplificación de laboratorio). Valores provisionales, con `N_SALIDAS = 2`:

| rol | ε_in | ε_out | garantía `"registro"` = min(ε_in, 2·ε_out) | garantía `"una_feature"` = min(ε_in/15, 2·ε_out) |
|---|---|---|---|---|
| analista | 1.0 | 0.5 | 1.0 | 0.067 |
| supervisor | 4.0 | 2.0 | 4.0 | 0.267 |

En `raw`/`legacy` el rol no interviene: ε_in = `EPSILON_IN_BASELINE` = 1.0 (el override
`epsilon_in` es solo de laboratorio y en `governed` se ignora). `config.validate_role_epsilons()`
avisa si algún rol tiene ε_in > `N_SALIDAS`·ε_out (ese ε_in no tendría efecto sobre la cota).

## Cómo correrlo

Desde `privacy-api/`:

```bash
pip install -r requirements-dev.txt
pytest                                   # toda la batería (incluye tests.py y test_input_privacy.py)
pytest tests/                            # solo niveles 1 y 2
python -m validacion.run_validacion --nivel todos --T 2000 --alpha 0.01 --seed 1 \
       --feature V4 --out results/validacion/
```

- `--nivel {2,3,todos}`, `--feature` acepta cualquier clave de `FEATURE_BOUNDS`,
  `--eps-in 1,15,45` y `--eps-out 0.5,1,2` cambian el barrido (escalas del Nivel 2 y Nivel 3; la
  tabla de garantías no lo usa: toma los ε por rol de `config`).
- Una ruta `--out` relativa se interpreta respecto a la **raíz del repositorio**
  (salida por defecto: `results/validacion/`).
- `--baseline` añade el baseline externo (ver [Baseline externo](#baseline-externo-respuesta-aleatorizada));
  `--eps-rr 0.5,1,2,3` cambia su barrido. Requiere `diffprivlib` (`requirements-dev.txt`).
- Salidas: `nivel2_analitica.{json,csv}`, `nivel2_garantias.csv` (una fila por rol, `n_sal = 2`),
  `nivel3_distinguibilidad.{json,csv}`
  y, con `--baseline`, `baseline_rr.{json,csv}` y `baseline_comparacion.csv`.
- Código de salida `1` si hay `VIOLACIÓN` o un control falla (hallazgo, no se ajusta el test).
- Opcional extremo a extremo (el **modelo entra en la cadena**; el servidor no está sembrado, así
  que no es reproducible): levantar modelo + API y añadir `--e2e-url http://localhost:8001`
  (`mode=legacy`, una sola muestra de ruido por request —el campo `noise_repetitions` se eliminó el 2026-12-05—, evento `is_fraud == 1`, ambos sentidos con α/2 cada uno).
  Por post-procesamiento ε_LB no puede superar `min(ε_in/n, ε_out)`.

## Nivel 3: método

Dos entradas vecinas, T consultas cada una, un evento fijado a priori y

```
ε_LB = ln( CP_inf(p̂₁) / CP_sup(p̂₀) )
```

con intervalos de Clopper-Pearson **unilaterales** (`scipy.stats.beta`) y α repartido α/2 por
proporción. Con probabilidad ≥ 1 − α, ε_LB ≤ ε real. No hay corrección por multiplicidad entre
las auditorías del barrido (cada una tiene probabilidad ≤ α de falsa violación).

- **Entrada:** `feature` (por defecto V4) en `low` vs `high`, resto del registro fijo; evento
  `salida_feature == high`. Cociente teórico exacto `e^{ε_in/n}` (`p₀ = ½e^{−ε_f}`, `p₁ = ½`).
- **Salida:** probabilidades 0 vs 1 (Δ = 1) con `apply_dp_to_probability`; evento `salida == 1`.
  Cociente teórico `e^{ε_out}`.
- **Techo:** el máximo ε_LB alcanzable es el de (k₀=0, k₁=T): `ln(a^{1/T}/(1−a^{1/T}))`, `a=α/2`.
  T=500, α=0.01 → 4.54; **T=2000, α=0.01 → 5.93**. `run_validacion` aborta si algún ε del barrido
  queda por encima del techo (hay que subir T).

### Cómo leer el veredicto

| Veredicto | Significa |
|---|---|
| `compatible` | ε_LB ≤ ε teórico. **No prueba nada**: solo que no se ha refutado la garantía. |
| `VIOLACIÓN` | ε_LB > ε teórico. El mecanismo no cumple su garantía: es un hallazgo. |
| `sin potencia` | ε teórico ≥ techo: la auditoría no puede resolverlo con este T. |

Mire también `eps_lb_esperado` y `resolucion` (= `eps_lb_esperado/eps_teorico`): son el ε_LB que
se obtendría con los conteos esperados si el mecanismo fuera exactamente el nominal. Si es ≈ 0,
`compatible` es poco informativo (con T=2000, ε_in=1 → ε por feature = 0.067 no es resoluble).

### Controles obligatorios

1. **Sin ruido** (ε = 1e30): ε_LB debe igualar el techo → el test tiene potencia. Con ε "grande
   pero finito" (p. ej. 1e6) el ruido no desaparece por redondeo y `p₁` queda en ½ (la mitad del
   ruido cae por debajo de `high`), por lo que ε_LB queda *por debajo* del techo; con 1e30 el ruido
   es inferior a la resolución de punto flotante y `high + ruido == high` siempre.
2. **Error inyectado** (escala b/2): ε_LB debe superar el ε teórico. Solo se exige cuando el análisis
   de potencia a priori (`eps_lb_esperado`, con el ε real inyectado) predice que es detectable; si no,
   se marca `sin potencia` y no cuenta como fallo.
3. **Mecanismo correcto:** ε_LB ≤ ε teórico. Si lo supera, es un hallazgo.

### Resultado de referencia (`--T 2000 --alpha 0.01 --seed 1 --feature V4`)

| Capa | ε teórico | ε_LB (correcto) | ε_LB con b/2 | Veredicto |
|---|---|---|---|---|
| entrada (ε_in=1 → 0.067/feature) | 0.067 | 0.000 | 0.031 (no detectable) | compatible |
| entrada (ε_in=15 → 1/feature) | 1 | 0.830 | 1.746 | compatible; bug detectado |
| entrada (ε_in=45 → 3/feature) | 3 | 2.555 | 5.179 | compatible; bug detectado |
| salida (ε_out=0.5) | 0.5 | 0.329 | 0.853 | compatible; bug detectado |
| salida (ε_out=1) | 1 | 0.706 | 1.621 | compatible; bug detectado |
| salida (ε_out=2) | 2 | 1.703 | 3.328 | compatible; bug detectado |
| sin ruido (ambas capas) | — | 5.932 = techo | — | potencia confirmada |
| e2e `legacy` (ε_in=45, ε_out=2) | 2 | 0.184 | — | compatible |

La corrida e2e usó el servicio de modelo que respondía en `localhost:8000` (modelo de ejemplo,
con poca sensibilidad a V4); es solo ilustrativa.

## Baseline externo: respuesta aleatorizada

Punto de comparación con la práctica estándar de DP local: la **respuesta aleatorizada**
(Warner, 1965) sobre la decisión binaria `is_fraud`, vía `diffprivlib.mechanisms.Binary`. Se publica
la etiqueta real con probabilidad `e^ε/(1+e^ε)` y la contraria con `1/(1+e^ε)`. Código en
`privacy-api/validacion/baseline_rr.py`; tests en `tests/test_baseline_rr.py`.

**Por qué este baseline.** Es otra *clase* de mecanismo (aleatoriza una etiqueta, no suma ruido
continuo) y otra arquitectura de protección, no otra variante de Laplace; es agnóstico al modelo
(solo necesita la etiqueta); y su garantía es exacta: ε con vecinos extremos (dos decisiones
opuestas). No se incluyen `LaplaceTruncated` ni otros Laplace: serían redundantes con la capa
existente.

**Qué protege cada enfoque (no son intercambiables).**

| Enfoque | Protege | Supone |
|---|---|---|
| Respuesta aleatorizada | el **resultado** de la consulta (la decisión publicada) | el contenido de la consulta llega sin ruido a quien evalúa el modelo |
| Input shield | el **contenido** de la consulta (las features) | — |
| Output shield | la **probabilidad** publicada (Δ = 1); la decisión derivada es post-procesamiento | — |

**Auditoría.** Reusa el Nivel 3 sin reimplementarlo (`eps_lb`, `techo_eps_lb`, `veredicto`,
`_auditar`): vecinos `decision=False` / `decision=True`, evento `salida == True`, p₀ = 1/(1+e^ε),
p₁ = e^ε/(1+e^ε). Mismos tres controles: mecanismo correcto, error inyectado (probabilidad de volteo
de 2ε en vez de la de ε) y sin ruido (ε=10³⁰, ε_LB = techo). Las filas tienen las mismas claves que
las del Nivel 3. Barrido por defecto ε ∈ {0.5, 1, 2, 3}.

**Calibración del instrumento.** Como la respuesta aleatorizada alcanza exactamente e^ε, su ε_LB
debería recuperar ε con el único límite del tamaño de muestra (Clopper-Pearson). Si aquí ε_LB
quedara lejos del esperado (`eps_lb_esperado`), el problema estaría en la auditoría y no en el
mecanismo.

**Comparación a igual ε nominal** (`results/validacion/baseline_comparacion.csv`; las primeras
líneas, que empiezan por `#`, son la lectura; con pandas: `read_csv(..., comment="#")`):

- `rr_prob_acierto`: `e^ε/(1+e^ε)` (forma cerrada).
- `wrapper_out_prob_acierto`: P(`prob_ruidosa > 0.5` coincide con `p > 0.5`) del output shield a
  `ε_out = ε`. Depende de `p`, por lo que se **simula** con la capa real sobre
  `p ∈ {0.01, 0.05, 0.10, 0.25, 0.40, 0.60, 0.75, 0.90, 0.95, 0.99}` y se promedia
  (`..._peor_p` = el mínimo; la forma cerrada por `p` es `1 − ½·e^{−ε|p−½|}`, usada como verificación en los tests).
- `wrapper_in_b_relativo`: `b/rango = n/ε_in = 15/ε`; cuánto ruido mete el input shield.
- `rr_eps_lb`, `wrapper_eps_lb` (output shield), `wrapper_in_eps_lb` (input shield, V4) y los
  `*_ajuste` = ε_LB/ε teórico. El ε teórico del input shield es ε/15 por feature.

Resultado de referencia (`--T 2000 --alpha 0.01 --seed 1`):

| ε | RR acierto | out acierto (peor p) | in b/rango | RR ε_LB (ajuste) | out ε_LB (ajuste) | in ε_LB |
|---|---|---|---|---|---|---|
| 0.5 | 62.2 % | 57.8 % (51.6 %) | 30 | 0.332 (0.66) | 0.328 (0.66) | 0.000 |
| 1 | 73.1 % | 63.8 % (53.6 %) | 15 | 0.883 (0.88) | 0.863 (0.86) | 0.000 |
| 2 | 88.1 % | 73.7 % (58.5 %) | 7.5 | 1.807 (0.90) | 1.678 (0.84) | 0.070 |
| 3 | 95.3 % | 80.0 % (62.7 %) | 5 | 2.659 (0.89) | 2.672 (0.89) | 0.152 |

**Lectura (neutral).** A igual ε nominal, la respuesta aleatorizada conserva más utilidad en la
decisión: con ε=1 acierta 73.1 %, frente a 63.8 % (promedio) del output shield. La diferencia
frente al **input shield** es de otro orden: con ε_in=1, `b=150` sobre un rango de 10
(`b/rango=15`) destruye las features en una consulta. Esto no invalida ninguno de los enfoques:
protegen objetos distintos (resultado vs. contenido de la consulta vs. probabilidad publicada), y los
ε nominales tampoco son equiparables (ε_in es un presupuesto por registro repartido entre 15
features; ε_out cubre una probabilidad con Δ=1; RR cubre una etiqueta binaria). La tabla compara
utilidad a igual parámetro, no igual garantía frente a un mismo adversario.

**Hallazgo sobre la auditoría.** Los controles del baseline se comportan como se espera (sin ruido
= techo; error inyectado → `VIOLACIÓN` en los 4 ε; mecanismo correcto → compatible) y el ε_LB
coincide con el esperado a partir de los conteos teóricos (`eps_lb_esperado`), de modo que el
instrumento está calibrado. Pero la expectativa de que el baseline quede *visiblemente* más ajustado
que las capas del wrapper **no se cumple frente al output shield**: ambos alcanzan exactamente el
cociente e^ε con vecinos extremos y el ajuste (ε_LB/ε ≈ 0.66–0.90) lo fija el tamaño de muestra, no
el mecanismo. Solo la capa de entrada queda lejos, y por la razón opuesta: su ε por feature
(ε_in/15 ≤ 0.2 en este barrido) está por debajo de lo que T=2000 puede resolver.

## Qué NO valida

- **No es una garantía sobre los datos de entrenamiento** ni sobre el modelo: valida el ruido que
  el wrapper añade a una consulta, no la privacidad del entrenamiento (DP-SGD, etc.).
- Las pruebas empíricas **no prueban DP**: solo pueden refutar o dejar de refutar. Una auditoría
  `compatible` con ε_LB ≪ ε no certifica nada.
- El Nivel 3 audita un único par de vecinos extremos y un único evento por capa; otros pares o
  eventos podrían (en un mecanismo defectuoso) distinguir más.
- Solo se cubre el mecanismo **Laplace**; el Gaussian no se valida.
- La aritmética de punto flotante de `np.random.laplace` no está cubierta (Mironov, 2012).
- No hay corrección por multiplicidad entre auditorías del barrido.

## Hallazgos del Nivel 1 (marcados `xfail`, no corregidos aquí)

Cada `xfail(strict=True)` describe el comportamiento *deseado* y falla hoy; si se corrige el
wrapper el XPASS estricto avisará de que hay que quitar la marca.

- `ε_in ≤ 0` y `ε_out ≤ 0` devuelven el valor **crudo** sin ruido (fail-open).
- `_apply_dp` captura cualquier excepción y devuelve el valor crudo (un fallo del generador filtra la probabilidad).
- `NaN` en una feature o en la probabilidad se propaga a la salida; `ε = NaN` produce salida NaN.
- Documentado (no es fallo): valores fuera de rango o `±inf` se recortan antes del ruido; si faltan
  features, `n` baja y cada feature presente recibe más ε (la suma sigue siendo ε_in).

## Hecho

- **2026-12-06 — `nivel2_garantias.csv` regenerado.** Antes se producía con `n_sal = 1`, barriendo
  `BARRIDO_EPS_IN × BARRIDO_EPS_OUT` y contra las políticas P1–P3 (ya eliminadas). Ahora tiene una
  fila por rol, con los ε de `config` y `n_sal = 2`
  (`garantia_por_consulta(..., n_salidas=config.N_SALIDAS)`): analista (ε_in 1.0, ε_out 0.5) →
  garantía 1.0; supervisor (ε_in 4.0, ε_out 2.0) → garantía 4.0 (con `n_sal = 1` habrían salido
  0.5 y 2.0). `ejecutar_nivel2` aborta con `ValueError` si `N_SALIDAS < 2` y
  `garantia_por_consulta` rechaza `n_salidas < 1`. `nivel2_analitica.json` registra `n_salidas`.
- **2026-12-06 — el rol también fija ε_in** en `mode=governed` (`select_epsilon_in`,
  `ROL_EPSILON_IN`); `raw`/`legacy` conservan la línea base `EPSILON_IN_BASELINE = 1.0`.
- **2026-12-06 — política P4 eliminada y cruce de ε corregido.** Ya no existe la política P4: el
  governor de políticas P1–P4 fue reemplazado por los selectores por rol (`output_epsilon_selector`),
  así que "que la política P4 rechace en vez de devolver el valor crudo" dejó de ser un pendiente.
  Y el cruce de ε en `privacy_layer.apply_dp_to_response` (donde `epsilon_prob` tomaba el ε de
  *entrada* en lugar del de *salida*) ya está corregido: el output shield usa solo ε_out para
  `fraud_probability` y `confidence_score`.
- **2026-12-06 — capas encendibles/apagables y experimento de comparación (Parte A + B).**
  Parámetro de experimento `capas` (`ambas` | `solo_entrada` | `solo_salida` | `ninguna`,
  `layer_config.py`) en `/predict`, sus alias y `/evaluate`, independiente del modo y del rol:
  cuando una capa está encendida su ε se decide como siempre; apagarla = **no añadir ruido**
  (no un ε enorme). `solo_salida` y `ninguna` entregan features sin proteger al modelo: solo en
  modo laboratorio (`EVALUATION_MODE = True`), fuera se rechazan con 403. La respuesta reporta
  qué capas estuvieron activas y con qué ε (`layer_experiment`), y la garantía por consulta se
  calcula según las capas activas. **`/evaluate` ahora aplica de verdad el ruido de entrada**
  cuando la configuración lo pide (cierra el pendiente histórico). El experimento de dos ejes
  (`validacion/comparacion_capas.py`) audita cada capa aislada por rol (ε_LB, Nivel 3; entrada
  contra ε_in/n, salida contra ε_out; `ninguna` como control de potencia; "sin potencia" nunca
  ε_LB = 0) y cruza con la utilidad de la cadena completa en las cuatro configuraciones y los dos
  roles; para `ambas` la privacidad de referencia es la garantía analítica del Nivel 2. Solo
  Laplace: el experimento se niega a auditar el Gaussiano. Resultados en
  `results/comparacion_capas/`.

## Trabajo pendiente (fuera de alcance, no implementado)

- Reparto de ε_in por relevancia de features (β_j); la feature auditada ya es un parámetro
  (hoy `V4`) para que, cuando existan los β_j, sea la de mayor β_j (el peor caso).
- Contador / acumulador de consultas por cliente.

- Autenticar el rol: hoy lo declara el cliente en el body (`rol`), así que la garantía de la tabla
  por rol vale para el rol *aplicado* y un cliente puede declarar el de menor protección.
- Sustituir `np.random.laplace` por un mecanismo seguro frente a punto flotante (OpenDP,
  diffprivlib) o aplicar la mitigación de Mironov.
- Endurecer el endpoint: `EVALUATION_MODE = False`, quitar `ground_truth` y `perturbation_detail`,
  ignorar overrides de ε y `mode=raw` fuera del laboratorio.
- Acumulador de presupuesto por cliente / rate limit (hoy `budget_allowed` no acumula).

## Caso de estudio: ataque de inversión

La validación anterior era un ataque de inversión sobre V4 (≈710 líneas, ≈10 h por experimento).
Su código está en el tag `v0-ataque-inversion` y sus resultados y documentación en
[`archivo/ataque_inversion/`](archivo/ataque_inversion/README.md). Son un caso de estudio
ilustrativo, no la validación principal. La atenuación `a` del Nivel 2
(`consultas_necesarias ~ 1/a²`) es el modelo de coste que explica por qué ese ataque necesita
tantas consultas.
