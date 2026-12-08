"""Renderizador del vídeo vertical 9:16 (45,0 s, 1080×1920, 30 fps) para Reox Lab.

Compone la búsqueda del recorrido cerrado del caballo en tablero 8×8 de
``simulacion.py`` mediante la regla de Warnsdorff, con casillas verdes y crema
sin números ni coordenadas, caballo negro en saltos en L, línea negra de trazo,
casillas visitadas en rojo, barra proporcional y contador en vivo «Casillas
visitadas: N» de 1 a 64, salto de cierre 64 → 1 destacado, explicación en
español de Warnsdorff y del ciclo hamiltoniano en grafo, desplazamiento por el
código fuente real y música propia CC0 1.0 de ``audio.py``.

Fases temporales (45,0 s = 1 350 fotogramas):
    0,0–10,0 s: panel con el código completo de ``simulacion.py``.
   10,0–14,0 s: tablero 8×8 inicial y reglas (Warnsdorff + grafo).
   14,0–36,0 s: recorrido del 1 al 64 con contador y barra en vivo + cierre.
   36,0–42,0 s: circuito cerrado destacado y resultados medidos.
   42,0–45,0 s: resumen medido y tarjeta de suscripción (``@reoxlab``).
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token

from audio import generar_musica_cc0
from simulacion import (
    ALTO_VIDEO_PX,
    ANCHO_VIDEO_PX,
    DURACION_CIERRE_S,
    DURACION_CODIGO_S,
    DURACION_INICIO_S,
    DURACION_RECORRIDO_S,
    DURACION_VIDEO_S,
    FPS_VIDEO,
    SEMILLA_BASE,
    TAMANO_TABLERO,
    TOTAL_CASILLAS,
    ResultadoRecorrido,
    buscar_recorrido_cerrado,
    calcular_estado_progreso,
    notacion_algebraica,
)


BASE = Path(__file__).resolve().parent
RUTA_LOGO = BASE / "assets/logo-v2.png"
RUTA_VIDEO = BASE / "video/ajedrez-recorrido-caballo-9x16-v100.mp4"
RUTA_CODIGO = BASE / "simulacion.py"

FUENTE_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FUENTE_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FUENTE_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

ANCHO = ANCHO_VIDEO_PX
ALTO = ALTO_VIDEO_PX
FPS = FPS_VIDEO
TOTAL_FOTOGRAMAS = int(round(DURACION_VIDEO_S * FPS))

# Geometría del tablero 8×8 sin números ni coordenadas.
MARGEN_MARCO_PX = 36
TAMANO_CASILLA_PX = 112
TABLERO_INT_PX = TAMANO_TABLERO * TAMANO_CASILLA_PX  # 896 px
TABLERO_TOTAL_PX = TABLERO_INT_PX + 2 * MARGEN_MARCO_PX  # 968 px
TABLERO_X0 = (ANCHO - TABLERO_TOTAL_PX) // 2  # 56 px
TABLERO_Y0 = 414

# Colores institucionales y del tablero 8×8 exigidos por SPEC.md.
FONDO_NEGRO = (6, 8, 12)
CASILLA_VERDE = (118, 150, 86)
CASILLA_CREMA = (238, 238, 210)
CASILLA_ROJA = (216, 40, 52)
BORDE_ROJA = (164, 24, 34)
MARCO_TABLERO = (16, 20, 26)
BORDE_MARCO = (62, 82, 68)
CABALLO_NEGRO = (14, 16, 20)
LINEA_NEGRA = (12, 14, 18)

BORDE_ORO = (204, 167, 87, 255)
ORO_BRILLANTE = (255, 209, 102, 255)
ORO_SUAVE = (223, 196, 130, 255)
CREMA_TITULO = (245, 236, 215, 255)
GRIS_TEXTO = (203, 213, 225, 255)
GRIS_TENUE = (148, 163, 184, 255)
BLANCO_PURO = (255, 255, 255, 255)
ROJO_PROGRESO = (222, 42, 56, 255)
ROJO_BRILLO = (255, 102, 114, 255)
FONDO_BARRA = (28, 36, 52, 255)
BORDE_PANEL = (42, 54, 80, 255)
CIERRE_ORO = (255, 216, 92, 255)
CIERRE_HALO = (255, 200, 64, 155)


@lru_cache(maxsize=24)
def _fuente(ruta: str, tamano: int) -> ImageFont.FreeTypeFont:
    """Carga y memoriza una fuente TrueType para renderizado rápido."""
    return ImageFont.truetype(ruta, tamano)


def _texto_centrado(
    dib: ImageDraw.ImageDraw,
    centro_xy: Tuple[float, float],
    texto: str,
    fuente: ImageFont.FreeTypeFont,
    relleno: Tuple[int, int, int, int],
) -> None:
    """Dibuja una cadena centrada horizontal y verticalmente en ``centro_xy``."""
    dib.text(centro_xy, texto, font=fuente, fill=relleno, anchor="mm")


@lru_cache(maxsize=4)
def cargar_logo(tamano: int = 148) -> Image.Image:
    """Carga ``assets/logo-v2.png`` y recorta sus esquinas con radio proporcional."""
    img = (
        Image.open(RUTA_LOGO)
        .convert("RGBA")
        .resize((tamano, tamano), Image.Resampling.LANCZOS)
    )
    mascara = Image.new("L", img.size, 0)
    dib = ImageDraw.Draw(mascara)
    radio = max(12, int(round(tamano * 0.16)))
    dib.rounded_rectangle((0, 0, tamano - 1, tamano - 1), radius=radio, fill=255)
    img.putalpha(mascara)
    return img


def _color_token(tipo: object) -> Tuple[int, int, int]:
    """Asigna colores de alto contraste para resaltado sintáctico de Python."""
    if tipo in Token.Comment:
        return (110, 127, 155)
    if tipo in Token.Keyword:
        return (244, 114, 182)
    if tipo in Token.Name.Function or tipo in Token.Name.Class:
        return (255, 209, 102)
    if tipo in Token.Name.Builtin:
        return (116, 212, 255)
    if tipo in Token.Literal.String:
        return (167, 243, 208)
    if tipo in Token.Literal.Number:
        return (253, 186, 116)
    if tipo in Token.Operator:
        return (147, 197, 253)
    return (226, 232, 240)


@lru_cache(maxsize=1)
def prerenderizar_codigo() -> Tuple[Image.Image, int]:
    """Rasteriza todo ``simulacion.py`` con resaltado de sintaxis y líneas numeradas."""
    codigo = RUTA_CODIGO.read_text(encoding="utf-8")
    lineas = codigo.splitlines()
    n_lineas = len(lineas)

    fuente = _fuente(FUENTE_MONO, 14)
    fuente_num = _fuente(FUENTE_MONO, 13)
    alto_linea = 20
    margen_sup = 20
    margen_inf = 32
    ancho_img = 976
    alto_img = margen_sup + n_lineas * alto_linea + margen_inf

    img = Image.new("RGB", (ancho_img, alto_img), (11, 17, 32))
    dib = ImageDraw.Draw(img)
    lexer = PythonLexer()

    for idx, linea in enumerate(lineas):
        y = margen_sup + idx * alto_linea
        if idx % 2 == 0:
            dib.rectangle((0, y - 2, ancho_img, y + alto_linea - 3), fill=(14, 22, 41))
        dib.text((12, y + 2), f"{idx + 1:3d}", font=fuente_num, fill=(75, 91, 120))

        x = 60
        for ttype, texto in lex(linea, lexer):
            limpio = texto.replace("\n", "")
            if not limpio:
                continue
            dib.text((x, y), limpio, font=fuente, fill=_color_token(ttype))
            bbox = dib.textbbox((x, y), limpio, font=fuente)
            x = bbox[2]
            if x > ancho_img - 14:
                break

    return img, n_lineas


@lru_cache(maxsize=1)
def _plantilla_cabecera_y_pie() -> Image.Image:
    """Construye la capa fija RGBA con el logo v2 arriba y «Simulado con Python» abajo."""
    capa = Image.new("RGBA", (ANCHO, ALTO), (0, 0, 0, 0))
    dib = ImageDraw.Draw(capa)

    dib.rounded_rectangle(
        (38, 38, 1042, 212),
        radius=24,
        fill=(10, 14, 22, 238),
        outline=BORDE_ORO,
        width=3,
    )
    logo = cargar_logo(148)
    capa.alpha_composite(logo, (48, 51))

    _texto_centrado(
        dib,
        (618, 96),
        "El recorrido del caballo",
        _fuente(FUENTE_SANS_BOLD, 35),
        CREMA_TITULO,
    )
    _texto_centrado(
        dib,
        (618, 152),
        "Tablero 8×8 · Regla de Warnsdorff · Ciclo cerrado",
        _fuente(FUENTE_SANS_BOLD, 21),
        ORO_SUAVE,
    )

    dib.rounded_rectangle(
        (320, 1838, 760, 1902),
        radius=18,
        fill=(8, 12, 18, 236),
        outline=(42, 54, 80, 225),
        width=2,
    )
    _texto_centrado(
        dib,
        (540, 1870),
        "Simulado con Python",
        _fuente(FUENTE_SANS_BOLD, 28),
        GRIS_TEXTO,
    )
    return capa


@lru_cache(maxsize=1)
def _sprite_caballo() -> Image.Image:
    """Genera el sprite RGBA del caballo de ajedrez negro con perfil limpio."""
    lado_hi = TAMANO_CASILLA_PX * 3
    img = Image.new("RGBA", (lado_hi, lado_hi), (0, 0, 0, 0))
    dib = ImageDraw.Draw(img)

    def pt(nx: float, ny: float) -> Tuple[float, float]:
        """Convierte coordenadas normalizadas [0, 1] a píxeles del lienzo."""
        return nx * lado_hi, ny * lado_hi

    # Sombra suave bajo el pedestal del caballo.
    dib.ellipse(
        (lado_hi * 0.20, lado_hi * 0.78, lado_hi * 0.84, lado_hi * 0.92),
        fill=(0, 0, 0, 115),
    )

    # Silueta clásica de caballo de ajedrez mirando a la izquierda.
    silueta = [
        pt(0.24, 0.84),
        pt(0.76, 0.84),
        pt(0.74, 0.75),
        pt(0.66, 0.72),
        pt(0.68, 0.56),
        pt(0.72, 0.39),
        pt(0.67, 0.24),
        pt(0.58, 0.14),
        pt(0.51, 0.10),
        pt(0.46, 0.17),
        pt(0.38, 0.19),
        pt(0.23, 0.30),
        pt(0.20, 0.39),
        pt(0.27, 0.44),
        pt(0.39, 0.42),
        pt(0.45, 0.44),
        pt(0.38, 0.56),
        pt(0.33, 0.72),
        pt(0.26, 0.75),
    ]
    # Halo sutil claro para mantener contraste sobre casillas rojas y línea negra.
    dib.polygon(silueta, fill=CABALLO_NEGRO + (255,), outline=(245, 240, 226, 225), width=6)

    # Base del pedestal y detalle de crin en negro sólido con filete tenue.
    dib.rounded_rectangle(
        (lado_hi * 0.21, lado_hi * 0.80, lado_hi * 0.79, lado_hi * 0.87),
        radius=10,
        fill=CABALLO_NEGRO + (255,),
        outline=(245, 240, 226, 220),
        width=4,
    )
    dib.line(
        [pt(0.55, 0.19), pt(0.62, 0.32), pt(0.61, 0.50)],
        fill=(220, 214, 198, 175),
        width=5,
    )
    dib.ellipse(
        (lado_hi * 0.34, lado_hi * 0.25, lado_hi * 0.39, lado_hi * 0.30),
        fill=(245, 240, 226, 230),
    )

    return img.resize((TAMANO_CASILLA_PX, TAMANO_CASILLA_PX), Image.Resampling.LANCZOS)


@lru_cache(maxsize=1)
def _tablero_base_8x8() -> Image.Image:
    """Construye el tablero 8×8 verde y crema sin números ni coordenadas."""
    img = Image.new("RGBA", (TABLERO_TOTAL_PX, TABLERO_TOTAL_PX), MARCO_TABLERO + (255,))
    dib = ImageDraw.Draw(img)

    dib.rounded_rectangle(
        (4, 4, TABLERO_TOTAL_PX - 5, TABLERO_TOTAL_PX - 5),
        radius=20,
        outline=(44, 58, 48, 255),
        width=4,
    )
    dib.rectangle(
        (
            MARGEN_MARCO_PX - 3,
            MARGEN_MARCO_PX - 3,
            MARGEN_MARCO_PX + TABLERO_INT_PX + 2,
            MARGEN_MARCO_PX + TABLERO_INT_PX + 2,
        ),
        outline=BORDE_MARCO + (255,),
        width=3,
    )

    for fila in range(TAMANO_TABLERO):
        y0 = MARGEN_MARCO_PX + fila * TAMANO_CASILLA_PX
        for col in range(TAMANO_TABLERO):
            x0 = MARGEN_MARCO_PX + col * TAMANO_CASILLA_PX
            color = CASILLA_CREMA if (fila + col) % 2 == 0 else CASILLA_VERDE
            dib.rectangle(
                (x0, y0, x0 + TAMANO_CASILLA_PX - 1, y0 + TAMANO_CASILLA_PX - 1),
                fill=color + (255,),
            )
    return img


def _centro_casilla(fila: int, col: int) -> Tuple[float, float]:
    """Devuelve las coordenadas ``(x, y)`` del centro de ``(fila, col)`` en 2D."""
    x = MARGEN_MARCO_PX + (col + 0.5) * TAMANO_CASILLA_PX
    y = MARGEN_MARCO_PX + (fila + 0.5) * TAMANO_CASILLA_PX
    return x, y


def _dibujar_punta_flecha(
    dib: ImageDraw.ImageDraw,
    p_origen: Tuple[float, float],
    p_destino: Tuple[float, float],
    color: Tuple[int, int, int, int],
    largo: float = 24.0,
    ancho_ala: float = 13.0,
) -> None:
    """Dibuja una punta de flecha orientada hacia ``p_destino`` sobre el tramo final."""
    dx = p_destino[0] - p_origen[0]
    dy = p_destino[1] - p_origen[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return
    ux, uy = dx / norm, dy / norm
    px, py = -uy, ux

    punta = (p_destino[0] - ux * 22.0, p_destino[1] - uy * 22.0)
    base = (punta[0] - ux * largo, punta[1] - uy * largo)
    izq = (base[0] + px * ancho_ala, base[1] + py * ancho_ala)
    der = (base[0] - px * ancho_ala, base[1] - py * ancho_ala)
    dib.polygon((punta, izq, der), fill=color)


def _renderizar_tablero_recorrido(
    res: ResultadoRecorrido,
    visitadas_n: int,
    frac_salto: float,
    indice_salto_activo: int | None,
    progreso_cierre: float,
    pulso_cierre: float,
) -> Image.Image:
    """Dibuja el tablero 8×8 con casillas rojas, línea negra, caballo y cierre."""
    tablero = _tablero_base_8x8().copy()
    dib = ImageDraw.Draw(tablero)

    # 1. Pintar de rojo todas las casillas ya visitadas (de 1 a 64).
    for idx in range(visitadas_n):
        fila, col = res.recorrido[idx]
        x0 = MARGEN_MARCO_PX + col * TAMANO_CASILLA_PX
        y0 = MARGEN_MARCO_PX + fila * TAMANO_CASILLA_PX
        dib.rectangle(
            (x0, y0, x0 + TAMANO_CASILLA_PX - 1, y0 + TAMANO_CASILLA_PX - 1),
            fill=CASILLA_ROJA + (255,),
            outline=BORDE_ROJA + (255,),
            width=2,
        )

    # 2. Trazar la línea negra continua del recorrido entre centros visitados.
    capa_trazo = Image.new("RGBA", (TABLERO_TOTAL_PX, TABLERO_TOTAL_PX), (0, 0, 0, 0))
    dib_trazo = ImageDraw.Draw(capa_trazo)

    centros = [_centro_casilla(*res.recorrido[i]) for i in range(visitadas_n)]
    if len(centros) >= 2:
        dib_trazo.line(centros, fill=LINEA_NEGRA + (248,), width=7, joint="curve")

    for cx, cy in centros:
        dib_trazo.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=LINEA_NEGRA + (250,))

    # 3. Posición del caballo negro (estático o saltando en L hacia destino).
    caballo_xy = centros[-1]
    caballo_escala = 1.0
    if indice_salto_activo is not None and 0 <= indice_salto_activo < TOTAL_CASILLAS - 1:
        p0 = _centro_casilla(*res.recorrido[indice_salto_activo])
        p1 = _centro_casilla(*res.recorrido[indice_salto_activo + 1])
        s = frac_salto * frac_salto * (3.0 - 2.0 * frac_salto)
        px = p0[0] + (p1[0] - p0[0]) * s
        py = p0[1] + (p1[1] - p0[1]) * s
        dib_trazo.line([p0, (px, py)], fill=LINEA_NEGRA + (248,), width=7)
        elevacion = math.sin(math.pi * s)
        caballo_xy = (px, py - 14.0 * elevacion)
        caballo_escala = 1.0 + 0.14 * elevacion

    # 4. Salto final de cierre 64 -> 1 destacado (línea que cierra el circuito).
    if progreso_cierre > 0.0:
        p_fin = _centro_casilla(*res.casilla_final)
        p_ini = _centro_casilla(*res.casilla_inicial)
        s_c = float(np.clip(progreso_cierre, 0.0, 1.0))
        px = p_fin[0] + (p_ini[0] - p_fin[0]) * s_c
        py = p_fin[1] + (p_ini[1] - p_fin[1]) * s_c

        alpha_halo = int(round(130 + 75 * pulso_cierre))
        dib_trazo.line([p_fin, (px, py)], fill=(255, 200, 64, alpha_halo), width=20)
        dib_trazo.line([p_fin, (px, py)], fill=CIERRE_ORO, width=8)

        if s_c >= 0.99:
            _dibujar_punta_flecha(dib_trazo, p_fin, p_ini, CIERRE_ORO)
            for cx, cy in (p_fin, p_ini):
                r_halo = 18.0 + 5.0 * pulso_cierre
                dib_trazo.ellipse(
                    (cx - r_halo, cy - r_halo, cx + r_halo, cy + r_halo),
                    outline=CIERRE_ORO,
                    width=4,
                )

        if s_c < 1.0:
            elevacion_c = math.sin(math.pi * s_c)
            caballo_xy = (px, py - 16.0 * elevacion_c)
            caballo_escala = 1.0 + 0.16 * elevacion_c
        else:
            caballo_xy = p_ini
            caballo_escala = 1.0 + 0.05 * pulso_cierre

    tablero.alpha_composite(capa_trazo)

    spr = _sprite_caballo()
    if abs(caballo_escala - 1.0) > 0.01:
        lado = int(round(TAMANO_CASILLA_PX * caballo_escala))
        spr = spr.resize((lado, lado), Image.Resampling.LANCZOS)
    else:
        lado = TAMANO_CASILLA_PX

    tablero.alpha_composite(
        spr,
        (int(round(caballo_xy[0] - lado * 0.5)), int(round(caballo_xy[1] - lado * 0.5))),
    )
    return tablero


def _dibujar_barra_progreso(
    dib: ImageDraw.ImageDraw,
    casillas_visitadas: int,
    subtitulo: str | None = None,
    color_subtitulo: Tuple[int, int, int, int] = ORO_BRILLANTE,
) -> None:
    """Dibuja la barra roja proporcional y el contador «Casillas visitadas: N»."""
    estado = calcular_estado_progreso(casillas_visitadas)

    dib.rounded_rectangle(
        (56, 232, 1024, 392),
        radius=20,
        fill=(10, 14, 22, 238),
        outline=BORDE_PANEL,
        width=2,
    )
    _texto_centrado(
        dib,
        (360, 274),
        estado.texto_contador,
        _fuente(FUENTE_SANS_BOLD, 34),
        BLANCO_PURO,
    )
    _texto_centrado(
        dib,
        (864, 274),
        f"{estado.casillas_visitadas} / {estado.total_casillas}",
        _fuente(FUENTE_SANS_BOLD, 32),
        ROJO_BRILLO,
    )

    bx0, bx1 = 94, 986
    by0, by1 = 312, 342
    ancho_b = bx1 - bx0
    lleno_x = bx0 + int(round(estado.proporcion * ancho_b))

    dib.rounded_rectangle((bx0, by0, bx1, by1), radius=12, fill=FONDO_BARRA)
    if lleno_x > bx0 + 4:
        dib.rounded_rectangle((bx0, by0, lleno_x, by1), radius=12, fill=ROJO_PROGRESO)
    dib.rounded_rectangle((bx0, by0, bx1, by1), radius=12, outline=(180, 195, 210, 175), width=2)

    if subtitulo:
        _texto_centrado(dib, (540, 368), subtitulo, _fuente(FUENTE_SANS_BOLD, 20), color_subtitulo)


def _dibujar_tarjeta_reglas(dib: ImageDraw.ImageDraw, res: ResultadoRecorrido) -> None:
    """Dibuja la explicación en español de Warnsdorff y teoría de grafos (10–14 s)."""
    dib.rounded_rectangle(
        (56, 1414, 1024, 1812),
        radius=22,
        fill=(10, 15, 25, 240),
        outline=BORDE_ORO,
        width=3,
    )
    _texto_centrado(
        dib,
        (540, 1466),
        "REGLA DE WARNSDORFF · TEORÍA DE GRAFOS",
        _fuente(FUENTE_SANS_BOLD, 25),
        ORO_BRILLANTE,
    )
    _texto_centrado(
        dib,
        (540, 1532),
        "Regla de Warnsdorff: mover a la casilla con menos salidas",
        _fuente(FUENTE_SANS_BOLD, 25),
        BLANCO_PURO,
    )
    _texto_centrado(
        dib,
        (540, 1590),
        "disponibles en el siguiente salto para no encerrar el camino.",
        _fuente(FUENTE_SANS, 22),
        GRIS_TEXTO,
    )
    _texto_centrado(
        dib,
        (540, 1660),
        "Grafo: cada casilla un vértice, cada salto legal una arista,",
        _fuente(FUENTE_SANS_BOLD, 23),
        ORO_SUAVE,
    )
    _texto_centrado(
        dib,
        (540, 1702),
        "el recorrido completo cerrado es un ciclo hamiltoniano.",
        _fuente(FUENTE_SANS_BOLD, 23),
        ORO_SUAVE,
    )
    _texto_centrado(
        dib,
        (540, 1766),
        f"Inicio medido: {res.esquina_usada} · {res.vertices_grafo} vértices · {res.aristas_grafo} aristas",
        _fuente(FUENTE_SANS, 20),
        GRIS_TENUE,
    )


def _dibujar_tarjeta_recorrido(
    dib: ImageDraw.ImageDraw,
    res: ResultadoRecorrido,
    visitadas_n: int,
    en_cierre: bool,
) -> None:
    """Dibuja la explicación concisa bajo el tablero durante el recorrido (14–36 s)."""
    dib.rounded_rectangle(
        (56, 1414, 1024, 1812),
        radius=22,
        fill=(10, 15, 25, 240),
        outline=CIERRE_ORO if en_cierre else BORDE_PANEL,
        width=3 if en_cierre else 2,
    )
    if en_cierre:
        _texto_centrado(
            dib,
            (540, 1474),
            "SALTO FINAL DE CIERRE (CASILLA 64 → CASILLA 1)",
            _fuente(FUENTE_SANS_BOLD, 26),
            CIERRE_ORO,
        )
        _texto_centrado(
            dib,
            (540, 1538),
            f"De {res.notacion_final} a {res.notacion_inicial} en un salto legal en L",
            _fuente(FUENTE_SANS_BOLD, 28),
            BLANCO_PURO,
        )
    else:
        _texto_centrado(
            dib,
            (540, 1474),
            "BÚSQUEDA CON LA REGLA DE WARNSDORFF",
            _fuente(FUENTE_SANS_BOLD, 24),
            ORO_BRILLANTE,
        )
        _texto_centrado(
            dib,
            (540, 1538),
            "Mover siempre a la casilla con menos salidas disponibles",
            _fuente(FUENTE_SANS_BOLD, 24),
            BLANCO_PURO,
        )

    _texto_centrado(
        dib,
        (540, 1614),
        "Grafo: cada casilla un vértice, cada salto legal una arista,",
        _fuente(FUENTE_SANS, 22),
        GRIS_TEXTO,
    )
    _texto_centrado(
        dib,
        (540, 1652),
        "el recorrido es un ciclo hamiltoniano de 64 casillas.",
        _fuente(FUENTE_SANS, 22),
        GRIS_TEXTO,
    )
    _texto_centrado(
        dib,
        (540, 1722),
        f"Casilla actual ({visitadas_n}/64): {notacion_algebraica(res.recorrido[visitadas_n - 1])}"
        f" · Inicio: {res.notacion_inicial} · Sin repetir casillas",
        _fuente(FUENTE_SANS_BOLD, 21),
        ORO_SUAVE,
    )
    _texto_centrado(
        dib,
        (540, 1768),
        "Tablero 8×8 · Casillas visitadas en rojo · Trazo negro del caballo",
        _fuente(FUENTE_SANS, 19),
        GRIS_TENUE,
    )


def _dibujar_tarjeta_cierre_y_medidos(
    dib: ImageDraw.ImageDraw,
    res: ResultadoRecorrido,
) -> None:
    """Dibuja el panel de cierre y cifras medidas bajo el tablero (36–42 s)."""
    dib.rounded_rectangle(
        (56, 1414, 1024, 1812),
        radius=22,
        fill=(10, 15, 25, 242),
        outline=CIERRE_ORO,
        width=3,
    )
    _texto_centrado(
        dib,
        (540, 1468),
        "CIRCUITO CERRADO · CICLO HAMILTONIANO",
        _fuente(FUENTE_SANS_BOLD, 28),
        CIERRE_ORO,
    )
    _texto_centrado(
        dib,
        (540, 1528),
        f"Casilla 1: {res.notacion_inicial}  ·  Casilla 64: {res.notacion_final}  ·  Cierre: {res.notacion_final} → {res.notacion_inicial}",
        _fuente(FUENTE_SANS_BOLD, 24),
        BLANCO_PURO,
    )
    _texto_centrado(
        dib,
        (540, 1592),
        f"Warnsdorff desde {res.esquina_usada} (sin forzar ruta)",
        _fuente(FUENTE_SANS_BOLD, 22),
        CREMA_TITULO,
    )
    estado_inf_izq = "sí cerró" if res.cerrado_desde_inf_izq else "quedó abierto"
    _texto_centrado(
        dib,
        (540, 1652),
        f"Desde a1 (semilla {res.semilla_base}) {estado_inf_izq}; cerrado en semilla {res.semilla_usada} ({res.intentos_realizados} intentos)",
        _fuente(FUENTE_SANS, 20),
        GRIS_TEXTO,
    )
    _texto_centrado(
        dib,
        (540, 1712),
        f"Grafo: {res.vertices_grafo} vértices, {res.aristas_grafo} aristas · {res.saltos_totales} saltos en L",
        _fuente(FUENTE_SANS_BOLD, 21),
        ORO_SUAVE,
    )
    _texto_centrado(
        dib,
        (540, 1766),
        "Regla de Warnsdorff: mover a la casilla con menos salidas",
        _fuente(FUENTE_SANS, 20),
        GRIS_TENUE,
    )


def _superponer_fase_codigo(
    lienzo: Image.Image,
    t_video: float,
    img_codigo: Image.Image,
    total_lineas: int,
) -> None:
    """Compone el panel de código desplazándose por todo ``simulacion.py`` (0–10 s)."""
    overlay = Image.new("RGBA", (ANCHO, ALTO), (0, 0, 0, 0))
    dib = ImageDraw.Draw(overlay)

    dib.rounded_rectangle(
        (38, 240, 1042, 1812),
        radius=22,
        fill=(11, 17, 32, 238),
        outline=BORDE_PANEL,
        width=3,
    )
    dib.rounded_rectangle(
        (38, 240, 1042, 330),
        radius=22,
        fill=(19, 29, 54, 248),
        outline=BORDE_PANEL,
        width=2,
    )
    dib.rectangle((38, 302, 1042, 330), fill=(19, 29, 54, 248))
    dib.line((38, 330, 1042, 330), fill=BORDE_PANEL, width=2)

    progreso = float(np.clip((t_video - 0.35) / 9.25, 0.0, 1.0))
    dib.text(
        (64, 264),
        f"simulacion.py · Código real ({total_lineas} líneas)",
        font=_fuente(FUENTE_SANS_BOLD, 24),
        fill=ORO_BRILLANTE,
    )
    dib.text(
        (64, 296),
        "Tablero 8×8 · Regla de Warnsdorff · Búsqueda de recorrido cerrado",
        font=_fuente(FUENTE_SANS, 18),
        fill=GRIS_TENUE,
    )
    dib.text(
        (1018, 274),
        f"{int(round(progreso * 100)):3d} %",
        font=_fuente(FUENTE_SANS_BOLD, 22),
        fill=GRIS_TEXTO,
        anchor="rm",
    )

    ventana_w = 976
    ventana_h = 1448
    recorrido_max = max(0, img_codigo.height - ventana_h)
    y_crop = int(round(progreso * recorrido_max))
    recorte = img_codigo.crop((0, y_crop, ventana_w, y_crop + ventana_h)).convert("RGBA")
    overlay.paste(recorte, (52, 344))

    if img_codigo.height > ventana_h:
        barra_h = max(60, int(round(ventana_h * (ventana_h / img_codigo.height))))
        barra_y = 344 + int(round(progreso * (ventana_h - barra_h)))
        dib.rounded_rectangle(
            (1030, barra_y, 1036, barra_y + barra_h),
            radius=3,
            fill=ORO_BRILLANTE,
        )

    lienzo.alpha_composite(overlay)


_CACHE_TARJETA: dict[Tuple[int, str], Image.Image] = {}


def _plantilla_tarjeta_final(res: ResultadoRecorrido) -> Image.Image:
    """Construye la pantalla final (42–45 s) con cifras medidas y tarjeta de suscripción."""
    clave = (res.semilla_usada, res.notacion_inicial)
    if clave in _CACHE_TARJETA:
        return _CACHE_TARJETA[clave]

    capa = Image.new("RGBA", (ANCHO, ALTO), (0, 0, 0, 0))
    dib = ImageDraw.Draw(capa)

    dib.rounded_rectangle(
        (38, 240, 1042, 1296),
        radius=26,
        fill=(10, 15, 25, 242),
        outline=BORDE_PANEL,
        width=3,
    )
    _texto_centrado(
        dib,
        (540, 300),
        "Resultados medidos · Recorrido cerrado",
        _fuente(FUENTE_SANS_BOLD, 34),
        ORO_BRILLANTE,
    )

    filas = (
        (
            "TABLERO Y GRAFO",
            f"8×8 ({res.vertices_grafo} vértices, {res.aristas_grafo} aristas legales de caballo)",
            CREMA_TITULO,
        ),
        (
            "REGLA DE WARNSDORFF",
            "Mover siempre a la casilla con menos salidas disponibles",
            GRIS_TEXTO,
        ),
        (
            "ESQUINA Y CASILLAS MEDIDAS",
            f"Inicio (1): {res.esquina_usada} · Final (64): {res.notacion_final}",
            ORO_SUAVE,
        ),
        (
            "CIERRE VERIFICADO DEL CICLO",
            f"Salto {res.notacion_final} → {res.notacion_inicial} legal · 64/64 casillas sin repetir",
            CIERRE_ORO,
        ),
        (
            "BÚSQUEDA REPRODUCIBLE",
            f"a1 semilla {res.semilla_base} abierto · cerrado en semilla {res.semilla_usada} ({res.intentos_realizados} intentos)",
            ORO_BRILLANTE,
        ),
    )

    y_f = 356
    for etq, txt, col in filas:
        dib.rounded_rectangle(
            (68, y_f, 1012, y_f + 162),
            radius=18,
            fill=(14, 21, 36, 246),
            outline=BORDE_PANEL,
            width=2,
        )
        dib.text((94, y_f + 32), etq, font=_fuente(FUENTE_SANS_BOLD, 19), fill=GRIS_TENUE)
        dib.text((94, y_f + 88), txt, font=_fuente(FUENTE_SANS_BOLD, 20), fill=col)
        y_f += 180

    # Tarjeta de suscripción exclusiva de los últimos 3 s (t >= 42,0 s).
    dib.rounded_rectangle(
        (38, 1322, 1042, 1790),
        radius=28,
        fill=(15, 22, 40, 248),
        outline=ORO_BRILLANTE,
        width=4,
    )
    logo_sub = cargar_logo(224)
    capa.alpha_composite(logo_sub, (64, 1444))

    dib.text(
        (324, 1448),
        "@reoxlab",
        font=_fuente(FUENTE_SANS_BOLD, 48),
        fill=ORO_BRILLANTE,
    )
    dib.text(
        (324, 1528),
        "Ciencia y tecnología sin humo",
        font=_fuente(FUENTE_SANS_BOLD, 34),
        fill=BLANCO_PURO,
    )
    dib.text(
        (324, 1604),
        "Audio propio CC0 1.0 · Simulado íntegramente en Python",
        font=_fuente(FUENTE_SANS, 22),
        fill=GRIS_TEXTO,
    )
    _CACHE_TARJETA[clave] = capa
    return capa


def calcular_estado_temporal_recorrido(
    t_video: float,
) -> Tuple[int, float, int | None, float]:
    """Mapea ``t_video`` en segundos al progreso exacto del recorrido (1..64) y cierre."""
    t_rec_ini = DURACION_CODIGO_S + DURACION_INICIO_S
    t_cierre_ini = t_rec_ini + DURACION_RECORRIDO_S

    if t_video < t_rec_ini:
        return 1, 0.0, None, 0.0

    if t_video >= t_cierre_ini:
        return TOTAL_CASILLAS, 0.0, None, 1.0

    t_loc = t_video - t_rec_ini
    dur_saltos = 20.6
    if t_loc < dur_saltos:
        progreso_saltos = (t_loc / dur_saltos) * float(TOTAL_CASILLAS - 1)
        idx_salto = min(TOTAL_CASILLAS - 2, int(math.floor(progreso_saltos)))
        frac = progreso_saltos - idx_salto
        visitadas_n = idx_salto + 1 + (1 if frac >= 0.92 else 0)
        return min(TOTAL_CASILLAS, visitadas_n), frac, idx_salto, 0.0

    # Últimos 1,4 s de la fase de recorrido: salto final 64 -> 1 cerrando el circuito.
    frac_cierre = float(np.clip((t_loc - dur_saltos) / (DURACION_RECORRIDO_S - dur_saltos), 0.0, 1.0))
    return TOTAL_CASILLAS, 0.0, None, frac_cierre


def componer_fotograma(
    cuadro: int,
    res: ResultadoRecorrido,
    img_codigo: Image.Image,
    total_lineas: int,
) -> np.ndarray:
    """Compone el fotograma RGB ``1 080 × 1 920`` correspondiente al índice ``cuadro``."""
    t_video = cuadro / float(FPS)
    t_inicio = DURACION_CODIGO_S
    t_recorrido = t_inicio + DURACION_INICIO_S
    t_cierre = t_recorrido + DURACION_RECORRIDO_S
    t_tarjeta = t_cierre + DURACION_CIERRE_S

    visitadas_n, frac_salto, idx_salto, prog_cierre = calcular_estado_temporal_recorrido(t_video)
    pulso_cierre = 0.5 + 0.5 * math.sin(2.0 * math.pi * 1.8 * max(0.0, t_video - t_cierre))

    lienzo = Image.new("RGBA", (ANCHO, ALTO), FONDO_NEGRO + (255,))
    dib_fondo = ImageDraw.Draw(lienzo)
    for radio, alpha_g in ((560, 22), (420, 32), (290, 38)):
        dib_fondo.ellipse(
            (540 - radio, 900 - radio, 540 + radio, 900 + radio),
            fill=(22, 34, 28, alpha_g),
        )

    tablero_img = _renderizar_tablero_recorrido(
        res,
        visitadas_n=visitadas_n,
        frac_salto=frac_salto,
        indice_salto_activo=idx_salto,
        progreso_cierre=prog_cierre,
        pulso_cierre=pulso_cierre,
    )
    lienzo.alpha_composite(tablero_img, (TABLERO_X0, TABLERO_Y0))

    if t_video < t_inicio:
        velo = Image.new("RGBA", (ANCHO, ALTO), (6, 8, 12, 130))
        lienzo.alpha_composite(velo)
        _superponer_fase_codigo(lienzo, t_video, img_codigo, total_lineas)
    elif t_video < t_recorrido:
        dib = ImageDraw.Draw(lienzo)
        _dibujar_barra_progreso(
            dib,
            visitadas_n,
            subtitulo=f"¿Visitará las 64 casillas y volverá al inicio ({res.notacion_inicial})?",
            color_subtitulo=ORO_BRILLANTE,
        )
        _dibujar_tarjeta_reglas(dib, res)
    elif t_video < t_cierre:
        dib = ImageDraw.Draw(lienzo)
        en_cierre = prog_cierre > 0.0
        sub = (
            f"Cerrando ciclo hamiltoniano: {res.notacion_final} → {res.notacion_inicial}"
            if en_cierre
            else "Regla de Warnsdorff · Saltos en L sin repetir casillas"
        )
        _dibujar_barra_progreso(
            dib,
            visitadas_n,
            subtitulo=sub,
            color_subtitulo=CIERRE_ORO if en_cierre else ORO_SUAVE,
        )
        _dibujar_tarjeta_recorrido(dib, res, visitadas_n, en_cierre=en_cierre)
    elif t_video < t_tarjeta:
        dib = ImageDraw.Draw(lienzo)
        _dibujar_barra_progreso(
            dib,
            TOTAL_CASILLAS,
            subtitulo=f"Ciclo cerrado verificado · Salto final {res.notacion_final} → {res.notacion_inicial}",
            color_subtitulo=CIERRE_ORO,
        )
        _dibujar_tarjeta_cierre_y_medidos(dib, res)
    else:
        velo = Image.new("RGBA", (ANCHO, ALTO), (6, 8, 12, 140))
        lienzo.alpha_composite(velo)
        lienzo.alpha_composite(_plantilla_tarjeta_final(res))

    lienzo.alpha_composite(_plantilla_cabecera_y_pie())
    return np.asarray(lienzo.convert("RGB"), dtype=np.uint8)


def renderizar_fotograma_aislado(t_video: float, ruta_png: Path) -> Path:
    """Renderiza un único fotograma PNG en ``t_video`` s para inspección visual rápida."""
    cuadro = int(np.clip(round(t_video * FPS), 0, TOTAL_FOTOGRAMAS - 1))
    res = buscar_recorrido_cerrado(SEMILLA_BASE)
    img_codigo, total_lineas = prerenderizar_codigo()
    rgb = componer_fotograma(cuadro, res, img_codigo, total_lineas)
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(ruta_png)
    return ruta_png


def renderizar_video(ruta_salida: Path = RUTA_VIDEO) -> Path:
    """Renderiza los 1 350 fotogramas y multiplexa el MP4 H.264/AAC con audio CC0 1.0."""
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_tmp = ruta_salida.with_suffix(".part.mp4")

    res = buscar_recorrido_cerrado(SEMILLA_BASE)
    img_codigo, total_lineas = prerenderizar_codigo()

    with TemporaryDirectory() as tmpdir:
        ruta_wav = Path(tmpdir) / "musica_cc0.wav"
        generar_musica_cc0(ruta_wav, duracion_s=DURACION_VIDEO_S)

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{ANCHO}x{ALTO}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(ruta_wav),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(ruta_tmp),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for cuadro in range(TOTAL_FOTOGRAMAS):
                rgb = componer_fotograma(cuadro, res, img_codigo, total_lineas)
                proc.stdin.write(rgb.tobytes())
        finally:
            proc.stdin.close()

        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg finalizó con código de error {ret}")

    ruta_tmp.replace(ruta_salida)
    return ruta_salida


if __name__ == "__main__":
    salida = renderizar_video()
    print(f"Vídeo renderizado correctamente en: {salida}")
