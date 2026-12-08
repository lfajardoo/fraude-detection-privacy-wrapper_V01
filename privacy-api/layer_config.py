"""Configuración de capas del experimento (Parte A).

Permite encender o apagar cada una de las dos capas de privacidad del wrapper de
forma INDEPENDIENTE del modo (raw/legacy/governed) y del rol. Es un parámetro de
EXPERIMENTO del privacy-api: nunca llega al modelo.

Cuatro configuraciones:
  - ambas         : entrada + salida (el sistema real). DEFAULT.
  - solo_entrada  : solo el input shield; la salida se publica sin ruido.
  - solo_salida   : solo el output shield; el modelo recibe las features SIN proteger.
  - ninguna       : ninguna capa; el modelo recibe las features sin proteger y la
                    salida se publica sin ruido.

Reglas:
  - Apagar una capa = NO añadir ruido en absoluto (no un ε enorme).
  - Cuando una capa está encendida, su ε se decide EXACTAMENTE como hoy (rol en
    governed, línea base/override en raw y legacy).
  - "solo_salida" y "ninguna" entregan features sin proteger al modelo: solo se
    permiten en modo laboratorio (config.EVALUATION_MODE = True) y van marcadas
    como tales. Fuera de laboratorio se rechazan.
"""

from __future__ import annotations

from enum import Enum

import config


class Capas(str, Enum):
    """Las cuatro configuraciones de capas del experimento."""
    AMBAS = "ambas"
    SOLO_ENTRADA = "solo_entrada"
    SOLO_SALIDA = "solo_salida"
    NINGUNA = "ninguna"


CAPAS_DEFAULT = Capas.AMBAS

_CON_ENTRADA = {Capas.AMBAS, Capas.SOLO_ENTRADA}
_CON_SALIDA = {Capas.AMBAS, Capas.SOLO_SALIDA}


class ConfiguracionCapasInvalida(ValueError):
    """El valor de `capas` no es una de las cuatro configuraciones."""


class RequiereLaboratorio(Exception):
    """La configuración expone features sin proteger y no estamos en laboratorio."""


def normalizar(valor) -> Capas:
    """Convierte un valor (str/Capas/None) en un miembro de `Capas`.

    None → CAPAS_DEFAULT. Cualquier otro valor inválido → ConfiguracionCapasInvalida.
    """
    if isinstance(valor, Capas):
        return valor
    if valor is None:
        return CAPAS_DEFAULT
    try:
        return Capas(str(valor).strip().lower())
    except ValueError:
        validas = [c.value for c in Capas]
        raise ConfiguracionCapasInvalida(
            f"capas inválida: {valor!r}. Válidas: {validas}"
        )


def entrada_activa(capas) -> bool:
    """True si el input shield debe añadir ruido a las features."""
    return normalizar(capas) in _CON_ENTRADA


def salida_activa(capas) -> bool:
    """True si el output shield debe añadir ruido a la probabilidad y la confianza."""
    return normalizar(capas) in _CON_SALIDA


def requiere_laboratorio(capas) -> bool:
    """True si la configuración entrega features sin proteger al modelo.

    Eso ocurre exactamente cuando la capa de entrada está apagada (solo_salida,
    ninguna): el modelo ve el valor real de la transacción.
    """
    return not entrada_activa(capas)


def laboratorio_activo() -> bool:
    """¿Estamos en modo laboratorio? Se lee EN VIVO de config.EVALUATION_MODE.

    EVALUATION_MODE ya es el interruptor de laboratorio del proyecto (expone
    valores originales/perturbados en la respuesta y debe ser False en producción).
    """
    return bool(getattr(config, "EVALUATION_MODE", False))


def validar_laboratorio(capas) -> Capas:
    """Rechaza las configuraciones de laboratorio fuera de laboratorio.

    Returns la Capas normalizada si es admisible; lanza RequiereLaboratorio si no.
    """
    c = normalizar(capas)
    if requiere_laboratorio(c) and not laboratorio_activo():
        raise RequiereLaboratorio(
            f"capas={c.value!r} entrega features SIN proteger al modelo; "
            "solo se permite en modo laboratorio (config.EVALUATION_MODE=True)."
        )
    return c


def descripcion(capas) -> dict:
    """Metadatos de la configuración para incluir en respuestas HTTP."""
    c = normalizar(capas)
    return {
        "capas": c.value,
        "entrada_activa": entrada_activa(c),
        "salida_activa": salida_activa(c),
        "requiere_laboratorio": requiere_laboratorio(c),
        "laboratorio": laboratorio_activo(),
    }
