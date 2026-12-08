"""Simulación reproducible del recorrido cerrado del caballo en tablero 8×8.

Busca un ciclo hamiltoniano de saltos en L del caballo sobre las 64 casillas de
un tablero 8×8 usando la regla heurística de Warnsdorff (elegir la casilla con
menos movimientos siguientes disponibles). Si la búsqueda desde la esquina
inferior izquierda no logra cerrar el ciclo hacia la casilla inicial, prueba las
demás esquinas del tablero y registra la utilizada sin forzar el resultado.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import random
from typing import List, Sequence, Tuple


TAMANO_TABLERO: int = 8
TOTAL_CASILLAS: int = TAMANO_TABLERO * TAMANO_TABLERO
SEMILLA_BASE: int = 42
MAX_SEMILLAS_BUSQUEDA: int = 500

ANCHO_VIDEO_PX: int = 1080
ALTO_VIDEO_PX: int = 1920
FPS_VIDEO: int = 30

DURACION_CODIGO_S: float = 10.0
DURACION_INICIO_S: float = 4.0
DURACION_RECORRIDO_S: float = 22.0
DURACION_CIERRE_S: float = 6.0
DURACION_TARJETA_S: float = 3.0
DURACION_VIDEO_S: float = (
    DURACION_CODIGO_S
    + DURACION_INICIO_S
    + DURACION_RECORRIDO_S
    + DURACION_CIERRE_S
    + DURACION_TARJETA_S
)

SALTOS_CABALLO: Tuple[Tuple[int, int], ...] = (
    (-2, -1),
    (-2, 1),
    (-1, -2),
    (-1, 2),
    (1, -2),
    (1, 2),
    (2, -1),
    (2, 1),
)

# Se prioriza la esquina inferior izquierda (a1); si no cierra, otras esquinas.
ESQUINAS_TABLERO: Tuple[Tuple[int, int], ...] = (
    (7, 0),
    (7, 7),
    (0, 0),
    (0, 7),
)

NOMBRES_ESQUINA: dict[Tuple[int, int], str] = {
    (7, 0): "esquina inferior izquierda",
    (7, 7): "esquina inferior derecha",
    (0, 0): "esquina superior izquierda",
    (0, 7): "esquina superior derecha",
}


@dataclass(frozen=True)
class EstadoProgreso:
    """Estado de la barra proporcional y del contador en vivo de casillas."""

    casillas_visitadas: int
    total_casillas: int
    proporcion: float
    texto_contador: str


@dataclass(frozen=True)
class ResultadoRecorrido:
    """Resultado completo y medido de la búsqueda cerrada con Warnsdorff."""

    recorrido: Tuple[Tuple[int, int], ...]
    casilla_inicial: Tuple[int, int]
    casilla_final: Tuple[int, int]
    notacion_inicial: str
    notacion_final: str
    esquina_usada: str
    cerrado_desde_inf_izq: bool
    semilla_base: int
    semilla_usada: int
    intentos_realizados: int
    es_cerrado: bool
    vertices_grafo: int
    aristas_grafo: int
    saltos_totales: int


def notacion_algebraica(casilla: Tuple[int, int]) -> str:
    """Convierte ``(fila, columna)`` en notación algebraica estándar ``a1``–``h8``."""
    fila, col = casilla
    if not (0 <= fila < TAMANO_TABLERO and 0 <= col < TAMANO_TABLERO):
        raise ValueError(f"Casilla fuera del tablero 8×8: {casilla}")
    return f"{'abcdefgh'[col]}{TAMANO_TABLERO - fila}"


def descripcion_esquina(casilla: Tuple[int, int]) -> str:
    """Devuelve el nombre legible en español de una esquina del tablero 8×8."""
    nombre = NOMBRES_ESQUINA.get(casilla, "casilla")
    return f"{nombre} ({notacion_algebraica(casilla)})"


def es_salto_legal(
    origen: Tuple[int, int],
    destino: Tuple[int, int],
) -> bool:
    """Comprueba si el desplazamiento entre dos casillas es un salto en L legal."""
    r0, c0 = origen
    r1, c1 = destino
    if not (
        0 <= r0 < TAMANO_TABLERO
        and 0 <= c0 < TAMANO_TABLERO
        and 0 <= r1 < TAMANO_TABLERO
        and 0 <= c1 < TAMANO_TABLERO
    ):
        return False
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    return (dr, dc) in ((1, 2), (2, 1))


def movimientos_legales_caballo(
    casilla: Tuple[int, int],
    visitadas: Sequence[Sequence[bool]] | None = None,
) -> List[Tuple[int, int]]:
    """Lista los saltos en L legales desde ``casilla``, omitiendo ya visitadas."""
    fila, col = casilla
    if not (0 <= fila < TAMANO_TABLERO and 0 <= col < TAMANO_TABLERO):
        raise ValueError(f"Casilla fuera del tablero 8×8: {casilla}")

    destinos: List[Tuple[int, int]] = []
    for df, dc in SALTOS_CABALLO:
        nf, nc = fila + df, col + dc
        if 0 <= nf < TAMANO_TABLERO and 0 <= nc < TAMANO_TABLERO:
            if visitadas is None or not visitadas[nf][nc]:
                destinos.append((nf, nc))
    return destinos


def contar_aristas_grafo() -> int:
    """Calcula el total de aristas legales del grafo del caballo en 8×8."""
    aristas = set()
    for fila in range(TAMANO_TABLERO):
        for col in range(TAMANO_TABLERO):
            origen = (fila, col)
            for destino in movimientos_legales_caballo(origen):
                aristas.add(tuple(sorted((origen, destino))))
    return len(aristas)


def calcular_estado_progreso(casillas_visitadas: int) -> EstadoProgreso:
    """Calcula el progreso proporcional y la etiqueta «Casillas visitadas: N»."""
    acotado = max(1, min(TOTAL_CASILLAS, int(casillas_visitadas)))
    return EstadoProgreso(
        casillas_visitadas=acotado,
        total_casillas=TOTAL_CASILLAS,
        proporcion=acotado / float(TOTAL_CASILLAS),
        texto_contador=f"Casillas visitadas: {acotado}",
    )


def intentar_warnsdorff(
    inicio: Tuple[int, int],
    semilla: int,
) -> Tuple[List[Tuple[int, int]], bool]:
    """Ejecuta un recorrido voraz con la regla de Warnsdorff desde ``inicio``.

    En cada paso evalúa los movimientos legales no visitados y escoge aquel con
    menor grado de salida hacia casillas aún libres, desempatando de forma
    reproducible con ``random.Random(semilla)``.
    """
    rng = random.Random(semilla)
    visitadas = [[False] * TAMANO_TABLERO for _ in range(TAMANO_TABLERO)]
    recorrido: List[Tuple[int, int]] = [inicio]
    visitadas[inicio[0]][inicio[1]] = True
    actual = inicio

    for _ in range(TOTAL_CASILLAS - 1):
        candidatos = []
        for nf, nc in movimientos_legales_caballo(actual, visitadas):
            grado = len(movimientos_legales_caballo((nf, nc), visitadas))
            candidatos.append((grado, rng.random(), nf, nc))
        if not candidatos:
            return recorrido, False
        candidatos.sort()
        _, _, sig_f, sig_c = candidatos[0]
        visitadas[sig_f][sig_c] = True
        recorrido.append((sig_f, sig_c))
        actual = (sig_f, sig_c)

    cerrado = (
        len(recorrido) == TOTAL_CASILLAS
        and es_salto_legal(recorrido[-1], recorrido[0])
    )
    return recorrido, cerrado


@lru_cache(maxsize=8)
def buscar_recorrido_cerrado(
    semilla_base: int = SEMILLA_BASE,
) -> ResultadoRecorrido:
    """Busca un recorrido cerrado del caballo mediante la regla de Warnsdorff.

    Empieza desde la esquina inferior izquierda; si el intento no cierra sobre
    la casilla inicial, explora las otras esquinas del tablero y avanza la
    semilla de desempate hasta hallar el primer ciclo hamiltoniano válido.
    """
    intentos = 0
    cerrado_inf_izq_inicial = False
    aristas = contar_aristas_grafo()

    for offset in range(MAX_SEMILLAS_BUSQUEDA):
        semilla = semilla_base + offset
        for esquina in ESQUINAS_TABLERO:
            intentos += 1
            ruta, cerrado = intentar_warnsdorff(esquina, semilla)
            if offset == 0 and esquina == (7, 0):
                cerrado_inf_izq_inicial = cerrado
            if not cerrado:
                continue

            if len(ruta) != TOTAL_CASILLAS or len(set(ruta)) != TOTAL_CASILLAS:
                continue
            if not all(
                es_salto_legal(ruta[i], ruta[i + 1])
                for i in range(TOTAL_CASILLAS - 1)
            ):
                continue
            if not es_salto_legal(ruta[-1], ruta[0]):
                continue

            return ResultadoRecorrido(
                recorrido=tuple(ruta),
                casilla_inicial=ruta[0],
                casilla_final=ruta[-1],
                notacion_inicial=notacion_algebraica(ruta[0]),
                notacion_final=notacion_algebraica(ruta[-1]),
                esquina_usada=descripcion_esquina(ruta[0]),
                cerrado_desde_inf_izq=cerrado_inf_izq_inicial,
                semilla_base=semilla_base,
                semilla_usada=semilla,
                intentos_realizados=intentos,
                es_cerrado=True,
                vertices_grafo=TOTAL_CASILLAS,
                aristas_grafo=aristas,
                saltos_totales=TOTAL_CASILLAS,
            )

    raise RuntimeError("No se encontró un recorrido cerrado en el rango buscado.")


if __name__ == "__main__":
    res = buscar_recorrido_cerrado(SEMILLA_BASE)
    print(f"Esquina usada: {res.esquina_usada}")
    print(f"Casilla inicial (1): {res.notacion_inicial} {res.casilla_inicial}")
    print(f"Casilla final (64): {res.notacion_final} {res.casilla_final}")
    print(f"Cerrado desde a1 en semilla {res.semilla_base}: {res.cerrado_desde_inf_izq}")
    print(f"Semilla usada: {res.semilla_usada} (intentos: {res.intentos_realizados})")
    print(f"Grafo: {res.vertices_grafo} vértices, {res.aristas_grafo} aristas")
    print(f"Ciclo cerrado verificado: {res.es_cerrado} ({res.saltos_totales} saltos)")
