"""Suite de pruebas para ajedrez-recorrido-caballo v1.0.0 (Reox Lab).

Verifica los 10 requisitos de ``SPEC.md`` más la integridad documental:
1. Tablero 8×8, 64 casillas sin números ni coordenadas.
2. Caballo: solo saltos en L legales; 64 casillas visitadas una vez (sin repetir).
3. Recorrido cerrado: la casilla 64 está a un salto legal de la casilla 1.
4. Búsqueda con regla de Warnsdorff; casilla inicial y final medidas y registradas.
5. Barra de progreso roja y contador «Casillas visitadas: N» sincronizados (1 a 64).
6. Colores: tablero verde/crema, caballo negro, línea negra, casillas visitadas rojas.
7. Salto de cierre (64 → 1) destacado en pantalla.
8. Regla de Warnsdorff y grafo explicados en español en pantalla.
9. Vídeo 45,0 s, 1080×1920, 30 fps, H.264/AAC con audio real, código completo,
   logo v2, «Simulado con Python» y tarjeta de suscripción solo en 42–45 s.
10. Texto de publicación actualizado con medidos, sin BORRADOR, X <= 280 y sin crédito.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from render import (
    FUENTE_SANS_BOLD,
    MARGEN_MARCO_PX,
    RUTA_LOGO,
    RUTA_VIDEO,
    TABLERO_X0,
    TABLERO_Y0,
    TAMANO_CASILLA_PX,
    _sprite_caballo,
    _tablero_base_8x8,
    calcular_estado_temporal_recorrido,
    cargar_logo,
    prerenderizar_codigo,
)
from simulacion import (
    SEMILLA_BASE,
    TAMANO_TABLERO,
    TOTAL_CASILLAS,
    buscar_recorrido_cerrado,
    calcular_estado_progreso,
    contar_aristas_grafo,
    es_salto_legal,
    intentar_warnsdorff,
    movimientos_legales_caballo,
    notacion_algebraica,
)


BASE = Path(__file__).resolve().parent.parent
RUTA_PUB_WORKSPACE = Path(
    "/home/rixuko/workspace/reoxlab/ajedrez-recorrido-caballo-texto-publicacion.md"
)


def _extraer_fotograma_rgb(ruta_video: Path, t_s: float) -> np.ndarray:
    """Extrae un fotograma RGB exacto del MP4 en el instante ``t_s``."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{t_s:.3f}",
        "-i",
        str(ruta_video),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    bruto = subprocess.check_output(cmd)
    return np.frombuffer(bruto, dtype=np.uint8).reshape((1920, 1080, 3))


def _correlacion_normalizada_max(imagen: np.ndarray, plantilla: np.ndarray) -> float:
    """Calcula la correlación cruzada normalizada (NCC) máxima por FFT."""
    img = imagen.astype(np.float64)
    tpl = plantilla.astype(np.float64)
    tpl = tpl - np.mean(tpl)
    norm_tpl = float(np.sqrt(np.sum(tpl**2)))
    if norm_tpl < 1e-9:
        return 0.0

    h, w = img.shape
    th, tw = tpl.shape
    if th > h or tw > w:
        return 0.0

    fh = int(2 ** np.ceil(np.log2(h + th - 1)))
    fw = int(2 ** np.ceil(np.log2(w + tw - 1)))

    cor = np.fft.irfft2(
        np.fft.rfft2(img, (fh, fw)) * np.conj(np.fft.rfft2(tpl, (fh, fw))),
        (fh, fw),
    )
    cor = cor[: h - th + 1, : w - tw + 1]

    pad_img = np.pad(img, ((1, 0), (1, 0)), mode="constant")
    pad_sq = np.pad(img**2, ((1, 0), (1, 0)), mode="constant")
    s1 = np.cumsum(np.cumsum(pad_img, axis=0), axis=1)
    s2 = np.cumsum(np.cumsum(pad_sq, axis=0), axis=1)

    suma = s1[th:, tw:] - s1[:-th, tw:] - s1[th:, :-tw] + s1[:-th, :-tw]
    suma2 = s2[th:, tw:] - s2[:-th, tw:] - s2[th:, :-tw] + s2[:-th, :-tw]
    area = float(th * tw)
    var = np.maximum(suma2 - (suma**2) / area, 1e-6)
    ncc = cor / (np.sqrt(var) * norm_tpl)
    return float(np.max(ncc))


def _plantilla_texto_gris(
    texto: str,
    tamano: int,
    fondo: tuple[int, int, int],
    color: tuple[int, int, int],
) -> np.ndarray:
    """Rasteriza un texto en escala de grises como plantilla para búsqueda por NCC."""
    fuente = ImageFont.truetype(FUENTE_SANS_BOLD, tamano)
    dummy = Image.new("RGB", (1100, 120), fondo)
    dib_d = ImageDraw.Draw(dummy)
    l, t, r, b = dib_d.textbbox((0, 0), texto, font=fuente)
    w = (r - l) + 16
    h = (b - t) + 16
    img = Image.new("RGB", (w, h), fondo)
    dib = ImageDraw.Draw(img)
    dib.text((8 - l, 8 - t), texto, font=fuente, fill=color)
    return np.asarray(img.convert("L"), dtype=np.float64)


def _centro_casilla_frame(casilla: tuple[int, int]) -> tuple[int, int]:
    """Devuelve las coordenadas ``(x, y)`` del centro de una casilla en el frame 1080×1920."""
    fila, col = casilla
    cx = TABLERO_X0 + MARGEN_MARCO_PX + int(round((col + 0.5) * TAMANO_CASILLA_PX))
    cy = TABLERO_Y0 + MARGEN_MARCO_PX + int(round((fila + 0.5) * TAMANO_CASILLA_PX))
    return cx, cy


def test_01_tablero_8x8_64_casillas() -> None:
    """Verifica tablero 8×8, 64 casillas únicas, 168 aristas del grafo y sin números."""
    assert TAMANO_TABLERO == 8
    assert TOTAL_CASILLAS == 64
    assert contar_aristas_grafo() == 168

    notaciones = {
        notacion_algebraica((f, c))
        for f in range(TAMANO_TABLERO)
        for c in range(TAMANO_TABLERO)
    }
    assert len(notaciones) == 64
    assert "a1" in notaciones and "h8" in notaciones

    # El tablero base alterna exactamente los colores crema y verde sin textos ni números.
    arr = np.asarray(_tablero_base_8x8(), dtype=np.uint8)
    for f in range(TAMANO_TABLERO):
        for c in range(TAMANO_TABLERO):
            cx = MARGEN_MARCO_PX + c * TAMANO_CASILLA_PX + TAMANO_CASILLA_PX // 2
            cy = MARGEN_MARCO_PX + f * TAMANO_CASILLA_PX + TAMANO_CASILLA_PX // 2
            parche = arr[cy - 20 : cy + 20, cx - 20 : cx + 20, :3]
            esperado = np.array([238, 238, 210] if (f + c) % 2 == 0 else [118, 150, 86])
            assert np.all(parche == esperado), f"Casilla ({f},{c}) alterada (posible texto/número)"


def test_02_caballo_saltos_en_l_64_casillas_sin_repeticiones() -> None:
    """Verifica saltos en L legales del caballo y visita exacta de las 64 casillas sin repetir."""
    assert len(movimientos_legales_caballo((0, 0))) == 2
    assert len(movimientos_legales_caballo((3, 3))) == 8
    assert es_salto_legal((7, 0), (5, 1)) is True
    assert es_salto_legal((7, 0), (6, 1)) is False
    assert es_salto_legal((0, 0), (-2, -1)) is False

    res = buscar_recorrido_cerrado(SEMILLA_BASE)
    assert len(res.recorrido) == 64
    assert len(set(res.recorrido)) == 64

    for idx in range(len(res.recorrido) - 1):
        origen = res.recorrido[idx]
        destino = res.recorrido[idx + 1]
        assert es_salto_legal(origen, destino), f"Salto ilegal en paso {idx}: {origen}->{destino}"


def test_03_recorrido_cerrado_64_a_1_verificado() -> None:
    """Comprueba matemáticamente que la casilla 64 está a un salto en L legal de la casilla 1."""
    res = buscar_recorrido_cerrado(SEMILLA_BASE)
    assert res.es_cerrado is True
    assert res.casilla_inicial == res.recorrido[0]
    assert res.casilla_final == res.recorrido[-1]
    assert es_salto_legal(res.casilla_final, res.casilla_inicial) is True
    assert res.saltos_totales == 64


def test_04_busqueda_warnsdorff_esquinas_y_medidos_reproducibles() -> None:
    """Verifica la regla de Warnsdorff, intento desde a1, otras esquinas y reproducibilidad."""
    ruta_a1, cerrado_a1 = intentar_warnsdorff((7, 0), SEMILLA_BASE)
    assert len(ruta_a1) == 64
    assert cerrado_a1 is False

    buscar_recorrido_cerrado.cache_clear()
    r1 = buscar_recorrido_cerrado(SEMILLA_BASE)
    buscar_recorrido_cerrado.cache_clear()
    r2 = buscar_recorrido_cerrado(SEMILLA_BASE)

    assert r1 == r2
    assert r1.cerrado_desde_inf_izq is False
    assert r1.notacion_inicial == "h8"
    assert r1.casilla_inicial == (0, 7)
    assert r1.notacion_final == "f7"
    assert r1.casilla_final == (1, 5)
    assert r1.semilla_base == 42
    assert r1.semilla_usada == 52
    assert r1.intentos_realizados == 44

    # Verificar que cada paso del recorrido elegido cumple la regla de mínimo grado disponible.
    visitadas = [[False] * TAMANO_TABLERO for _ in range(TAMANO_TABLERO)]
    visitadas[r1.recorrido[0][0]][r1.recorrido[0][1]] = True
    for i in range(TOTAL_CASILLAS - 1):
        actual = r1.recorrido[i]
        elegido = r1.recorrido[i + 1]
        cands = movimientos_legales_caballo(actual, visitadas)
        grados = {c: len(movimientos_legales_caballo(c, visitadas)) for c in cands}
        assert grados[elegido] == min(grados.values()), f"No siguió Warnsdorff en paso {i + 1}"
        visitadas[elegido[0]][elegido[1]] = True


def test_05_barra_progreso_y_contador_sincronizados() -> None:
    """Verifica la barra roja proporcional y el contador «Casillas visitadas: N» (1 a 64)."""
    for n in range(1, 65):
        est = calcular_estado_progreso(n)
        assert est.casillas_visitadas == n
        assert est.proporcion == pytest.approx(n / 64.0)
        assert est.texto_contador == f"Casillas visitadas: {n}"

    assert calcular_estado_temporal_recorrido(11.5)[0] == 1
    assert 1 < calcular_estado_temporal_recorrido(24.0)[0] < 64
    assert calcular_estado_temporal_recorrido(35.5)[0] == 64
    assert calcular_estado_temporal_recorrido(38.0)[0] == 64

    assert RUTA_VIDEO.exists()
    for t_s, esperado in ((11.5, "Casillas visitadas: 1"), (38.0, "Casillas visitadas: 64")):
        frame = _extraer_fotograma_rgb(RUTA_VIDEO, t_s)
        gris = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float64)
        tpl = _plantilla_texto_gris(esperado, 34, fondo=(10, 14, 22), color=(255, 255, 255))
        ncc = _correlacion_normalizada_max(gris[235:315, 65:660], tpl)
        assert ncc > 0.85, f"Falta contador «{esperado}» en t={t_s}s (NCC={ncc:.3f})"

    # En t=38s la barra de progreso debe estar completamente llena de rojo.
    frame_fin = _extraer_fotograma_rgb(RUTA_VIDEO, 38.0)
    barra = frame_fin[322:332, 102:978]
    rojos = (barra[:, :, 0] > 180) & (barra[:, :, 1] < 70) & (barra[:, :, 2] < 80)
    assert np.mean(rojos) > 0.92


def test_06_colores_tablero_caballo_linea_y_casillas_rojas() -> None:
    """Verifica colores verde/crema, caballo negro, línea negra y casillas visitadas rojas."""
    spr = np.asarray(_sprite_caballo(), dtype=np.uint8)
    opacos = spr[spr[:, :, 3] > 200]
    negros = (opacos[:, 0] < 35) & (opacos[:, 1] < 35) & (opacos[:, 2] < 35)
    assert np.mean(negros) > 0.72, "El sprite del caballo debe ser predominantemente negro"

    res = buscar_recorrido_cerrado(SEMILLA_BASE)
    frame_ini = _extraer_fotograma_rgb(RUTA_VIDEO, 11.5)
    # Casilla inicial h8 (0, 7) ya está roja; casillas no visitadas siguen verde/crema.
    cx_ini, cy_ini = _centro_casilla_frame(res.casilla_inicial)
    esquina_parche = frame_ini[cy_ini - 45 : cy_ini - 25, cx_ini - 45 : cx_ini - 25]
    assert np.mean(esquina_parche[:, :, 0]) > 180 and np.mean(esquina_parche[:, :, 1]) < 70

    cx_a8, cy_a8 = _centro_casilla_frame((0, 0))
    crema = frame_ini[cy_a8 - 10 : cy_a8 + 10, cx_a8 - 10 : cx_a8 + 10]
    assert np.mean(np.abs(crema.mean(axis=(0, 1)) - np.array([238, 238, 210]))) < 12.0

    cx_b8, cy_b8 = _centro_casilla_frame((0, 1))
    verde = frame_ini[cy_b8 - 10 : cy_b8 + 10, cx_b8 - 10 : cx_b8 + 10]
    assert np.mean(np.abs(verde.mean(axis=(0, 1)) - np.array([118, 150, 86]))) < 12.0

    # En t=38s todas las 64 casillas están rojas y la línea de trazo es negra.
    frame_fin = _extraer_fotograma_rgb(RUTA_VIDEO, 38.0)
    area_tablero = frame_fin[
        TABLERO_Y0 + MARGEN_MARCO_PX : TABLERO_Y0 + MARGEN_MARCO_PX + 8 * TAMANO_CASILLA_PX,
        TABLERO_X0 + MARGEN_MARCO_PX : TABLERO_X0 + MARGEN_MARCO_PX + 8 * TAMANO_CASILLA_PX,
    ]
    pix_rojos = (area_tablero[:, :, 0] > 180) & (area_tablero[:, :, 1] < 70) & (area_tablero[:, :, 2] < 80)
    pix_negros = (area_tablero[:, :, 0] < 35) & (area_tablero[:, :, 1] < 35) & (area_tablero[:, :, 2] < 35)
    assert np.mean(pix_rojos) > 0.70
    assert np.mean(pix_negros) > 0.04


def test_07_salto_de_cierre_destacado_en_pantalla() -> None:
    """Verifica que el salto final 64 → 1 aparece destacado en oro luminoso en pantalla."""
    res = buscar_recorrido_cerrado(SEMILLA_BASE)
    frame = _extraer_fotograma_rgb(RUTA_VIDEO, 38.0)

    p_fin = _centro_casilla_frame(res.casilla_final)
    p_ini = _centro_casilla_frame(res.casilla_inicial)
    # Muestra a mitad del segmento de cierre f7 -> h8.
    mx = int(round((p_fin[0] + p_ini[0]) * 0.5))
    my = int(round((p_fin[1] + p_ini[1]) * 0.5))
    parche = frame[my - 14 : my + 14, mx - 14 : mx + 14]
    oro_destacado = (parche[:, :, 0] > 225) & (parche[:, :, 1] > 175) & (parche[:, :, 2] < 135)
    assert np.count_nonzero(oro_destacado) > 80, "Falta el salto de cierre destacado en oro"

    gris = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float64)
    tpl = _plantilla_texto_gris(
        "CIRCUITO CERRADO · CICLO HAMILTONIANO",
        28,
        fondo=(10, 15, 25),
        color=(255, 216, 92),
    )
    ncc = _correlacion_normalizada_max(gris[1430:1510, 80:1000], tpl)
    assert ncc > 0.85


def test_08_regla_warnsdorff_y_grafo_en_espanol_en_pantalla() -> None:
    """Comprueba que la regla de Warnsdorff y el grafo hamiltoniano se explican en español."""
    frame_reglas = _extraer_fotograma_rgb(RUTA_VIDEO, 11.5)
    gris = np.asarray(Image.fromarray(frame_reglas).convert("L"), dtype=np.float64)

    tpl_w = _plantilla_texto_gris(
        "Regla de Warnsdorff: mover a la casilla con menos salidas",
        25,
        fondo=(10, 15, 25),
        color=(255, 255, 255),
    )
    tpl_g1 = _plantilla_texto_gris(
        "Grafo: cada casilla un vértice, cada salto legal una arista,",
        23,
        fondo=(10, 15, 25),
        color=(223, 196, 130),
    )
    tpl_g2 = _plantilla_texto_gris(
        "el recorrido completo cerrado es un ciclo hamiltoniano.",
        23,
        fondo=(10, 15, 25),
        color=(223, 196, 130),
    )
    assert _correlacion_normalizada_max(gris[1490:1575, 60:1020], tpl_w) > 0.85
    assert _correlacion_normalizada_max(gris[1620:1700, 60:1020], tpl_g1) > 0.85
    assert _correlacion_normalizada_max(gris[1665:1745, 60:1020], tpl_g2) > 0.85


def test_09_video_45s_1080x1920_30fps_audio_codigo_logo_pie_tarjeta() -> None:
    """Comprueba duración 45,0 s, 1080×1920, 30 fps, audio real, código, logo v2, pie y tarjeta."""
    assert RUTA_VIDEO.exists(), f"No existe el vídeo esperado en {RUTA_VIDEO}"
    assert RUTA_LOGO.exists()

    cmd_probe = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(RUTA_VIDEO),
    ]
    info = json.loads(subprocess.check_output(cmd_probe).decode("utf-8"))
    dur = float(info["format"]["duration"])
    assert dur == 45.0

    streams_v = [s for s in info["streams"] if s["codec_type"] == "video"]
    streams_a = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(streams_v) == 1
    assert len(streams_a) == 1

    sv = streams_v[0]
    assert sv["codec_name"] == "h264" and streams_a[0]["codec_name"] == "aac"
    assert int(sv["nb_frames"]) == 1350
    assert int(sv["width"]) == 1080
    assert int(sv["height"]) == 1920
    num, den = (int(p) for p in sv["r_frame_rate"].split("/"))
    assert num / den == pytest.approx(30.0, abs=0.05)

    cmd_audio = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(RUTA_VIDEO),
        "-vn",
        "-f",
        "s16le",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-",
    ]
    pcm = np.frombuffer(subprocess.check_output(cmd_audio), dtype=np.int16).astype(np.float64)
    rms = float(np.sqrt(np.mean(pcm**2)))
    assert rms > 400.0

    logo_gris = np.asarray(cargar_logo(148).convert("L"), dtype=np.float64)
    pie_tpl = _plantilla_texto_gris(
        "Simulado con Python",
        28,
        fondo=(8, 12, 18),
        color=(203, 213, 225),
    )
    codigo_tpl = _plantilla_texto_gris(
        "simulacion.py",
        24,
        fondo=(19, 29, 54),
        color=(255, 209, 102),
    )
    sub_tpl = _plantilla_texto_gris(
        "Ciencia y tecnología sin humo",
        34,
        fondo=(15, 22, 40),
        color=(255, 255, 255),
    )
    reox_tpl = _plantilla_texto_gris(
        "@reoxlab",
        48,
        fondo=(15, 22, 40),
        color=(255, 209, 102),
    )

    imagen_codigo, lineas = prerenderizar_codigo()
    assert lineas == len((BASE / "simulacion.py").read_text(encoding="utf-8").splitlines())
    for instante, desplazamiento in ((0.0, 0), (9.8, imagen_codigo.height - 1448)):
        frame = _extraer_fotograma_rgb(RUTA_VIDEO, instante)
        visible = frame[344:1792, 52:1028].astype(float)
        esperado = np.asarray(
            imagen_codigo.crop((0, desplazamiento, 976, desplazamiento + 1448)),
            dtype=float,
        )
        assert np.mean(np.abs(visible - esperado)) < 6.0

    for t_s in (1.0, 11.5, 24.0, 38.0, 44.0):
        frame = _extraer_fotograma_rgb(RUTA_VIDEO, t_s)
        gris = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float64)

        ncc_logo = _correlacion_normalizada_max(gris[35:215, 35:220], logo_gris)
        ncc_pie = _correlacion_normalizada_max(gris[1830:1910, 315:765], pie_tpl)
        assert ncc_logo > 0.85, f"Logo v2 ausente en t={t_s}s (NCC={ncc_logo:.3f})"
        assert ncc_pie > 0.85, f"«Simulado con Python» ausente en t={t_s}s (NCC={ncc_pie:.3f})"

        if t_s < 10.0:
            ncc_cod = _correlacion_normalizada_max(gris[240:330, 38:520], codigo_tpl)
            assert ncc_cod > 0.85, f"Panel de código ausente en t={t_s}s (NCC={ncc_cod:.3f})"

        zona_sub = gris[1320:1800, 35:1045]
        ncc_sub = _correlacion_normalizada_max(zona_sub, sub_tpl)
        ncc_reox = _correlacion_normalizada_max(zona_sub, reox_tpl)
        if t_s < 42.0:
            assert ncc_sub < 0.65 and ncc_reox < 0.50, f"Tarjeta adelantada en t={t_s}s"
        else:
            assert ncc_sub > 0.90 and ncc_reox > 0.90, f"Falta tarjeta en t={t_s}s"


def test_10_texto_publicacion_docstrings_y_sin_credito() -> None:
    """Verifica texto de publicación actualizado sin BORRADOR, X <= 280 y sin créditos."""
    prohibidos = (
        "Inspirado en",
        "Fuente original",
        "instagram.com/reel/",
        "mathswithmuza",
        "DgiL0ubRg5T",
        "The Knight's Tour",
        "Will it Visit Every Square",
    )

    for nombre in ("simulacion.py", "audio.py", "render.py"):
        ruta = BASE / nombre
        codigo = ruta.read_text(encoding="utf-8")
        arbol = ast.parse(codigo)
        assert ast.get_docstring(arbol), f"Falta docstring de módulo en {nombre}"
        for nodo in ast.walk(arbol):
            if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(nodo)
                assert doc and len(doc.strip()) >= 10, f"Falta docstring en {nombre}:{nodo.name}"

        for cadena in prohibidos:
            assert cadena not in codigo, f"Cadena prohibida '{cadena}' encontrada en {nombre}"

    ruta_pub = BASE / "texto-publicacion.md"
    assert ruta_pub.exists(), f"Falta texto de publicación en {ruta_pub}"
    texto_pub = ruta_pub.read_text(encoding="utf-8")
    assert RUTA_PUB_WORKSPACE.exists(), f"Falta copia en {RUTA_PUB_WORKSPACE}"
    assert RUTA_PUB_WORKSPACE.read_text(encoding="utf-8") == texto_pub

    assert "BORRADOR" not in texto_pub.upper()
    assert "h8" in texto_pub and "f7" in texto_pub
    assert "64" in texto_pub and "52" in texto_pub
    for cadena in prohibidos:
        assert cadena not in texto_pub, f"Cadena prohibida '{cadena}' en {ruta_pub}"

    assert "## X" in texto_pub
    texto_x = texto_pub.split("## X", 1)[1].strip()
    assert 40 <= len(texto_x) <= 280, (
        f"El texto de X mide {len(texto_x)} caracteres (máximo 280)"
    )
