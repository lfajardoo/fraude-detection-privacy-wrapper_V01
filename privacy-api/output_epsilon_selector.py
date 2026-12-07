"""
Selectores de épsilon por rol: ε_out (output shield) y ε_in (input shield).

Reemplaza el governor de políticas P1–P4. Eligen ε basándose SOLO en
información pública de la petición (por ahora, el rol del cliente).
Punto de extensión para futuros selectores: cualquier futuro parámetro
debe ser público (metadatos del canal, rol, etc.), NUNCA p, conf, is_fraud
ni una feature de la transacción.

Ambos selectores viven en este módulo aunque el nombre diga "output": es lo
menos invasivo (no cambia los imports de `select_epsilon_out` ni el COPY del
Dockerfile) y deja la misma garantía estructural en un solo sitio: la firma de
cada selector es `(rol=None)` y no puede aceptar p/conf/is_fraud/features
(tests.py lo comprueba por introspección).

LAB ONLY: el rol NO está autenticado; es una simplificación de laboratorio.
"""

from config import ROL_EPSILON_IN, ROL_EPSILON_OUT, ROL_DEFAULT


def _epsilon_por_rol(tabla: dict, rol: str = None) -> float:
    """Búsqueda común: rol None → ROL_DEFAULT; rol fuera de la tabla → ValueError."""
    if rol is None:
        rol = ROL_DEFAULT
    if rol not in tabla:
        raise ValueError(
            f"rol inválido: {rol!r}. Válidos: {sorted(tabla)}"
        )
    return tabla[rol]


def select_epsilon_out(rol: str = None) -> float:
    """
    Selecciona ε_out para el output shield según el rol del cliente.

    Invariante: la firma NO acepta p, conf, is_fraud ni features. Esto es
    deliberado para garantizar independencia del dato (misma ε para la
    misma petición pública).

    Args:
        rol: identificador del rol. Si es None, se usa ROL_DEFAULT.

    Returns:
        float: épsilon de salida para el output shield.

    Raises:
        ValueError: si el rol no está en la tabla ROL_EPSILON_OUT.
    """
    return _epsilon_por_rol(ROL_EPSILON_OUT, rol)


def select_epsilon_in(rol: str = None) -> float:
    """
    Selecciona ε_in (presupuesto TOTAL del input shield) según el rol del cliente.

    Simétrico a `select_epsilon_out`. Misma invariante: la firma NO acepta p,
    conf, is_fraud ni features, de modo que ε_in no puede depender del dato.

    Args:
        rol: identificador del rol. Si es None, se usa ROL_DEFAULT.

    Returns:
        float: ε_in total del input shield (se reparte uniforme entre las features).

    Raises:
        ValueError: si el rol no está en la tabla ROL_EPSILON_IN.
    """
    return _epsilon_por_rol(ROL_EPSILON_IN, rol)
