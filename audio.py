"""Síntesis de música instrumental propia bajo dominio público CC0 1.0.

Genera algorítmicamente en Python una pista estéreo de 45,0 s sincronizada con
las cinco fases de «ajedrez-recorrido-caballo»:
- 0–10 s: pulsos analíticos durante el desplazamiento de ``simulacion.py``.
- 10–14 s: presentación del tablero 8×8, la regla de Warnsdorff y el grafo.
- 14–36 s: cadencia rítmica sincronizada con los saltos en L del recorrido y
  el salto de cierre de la casilla 64 a la 1.
- 36–42 s: resolución armónica sobre el circuito cerrado y los medidos.
- 42–45 s: cadencia final en la tarjeta de suscripción.

Sin muestras externas; dedicada al dominio público bajo CC0 1.0 Universal.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple
import wave

import numpy as np

from simulacion import (
    DURACION_CIERRE_S,
    DURACION_CODIGO_S,
    DURACION_INICIO_S,
    DURACION_RECORRIDO_S,
    DURACION_VIDEO_S,
)


LICENCIA_AUDIO: str = "CC0 1.0 Universal (Dominio Público)"
OBRA_AUTOR: str = "Reox Lab · Síntesis digital algorítmica en Python (CC0 1.0)"


def nota_hz(semitonos_desde_la4: int) -> float:
    """Convierte un desplazamiento en semitonos respecto a La4 (440 Hz) a hercios."""
    return 440.0 * (2.0 ** (semitonos_desde_la4 / 12.0))


def _mezclar_pulso_arm(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    t0: float,
    freq: float,
    dur: float,
    amp: float,
    pan: float,
    sr: int,
) -> None:
    """Superpone una nota sintética suave con armónicos atenuados y panorámica."""
    i0 = int(round(t0 * sr))
    n = int(round(dur * sr))
    if i0 < 0 or i0 >= len(buf_l) or n <= 0:
        return
    i1 = min(i0 + n, len(buf_l))
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    ataque = np.minimum(t / 0.008, 1.0)
    caida = np.exp(-t * (4.6 / max(dur, 0.12)))
    onda = (
        0.64 * np.sin(2.0 * np.pi * freq * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq * t) * np.exp(-t * 4.2)
        + 0.11 * np.sin(2.0 * np.pi * 3.0 * freq * t) * np.exp(-t * 6.8)
    )
    senal = amp * ataque * caida * onda
    pan_ac = float(np.clip(pan, -1.0, 1.0))
    gan_l = math.sqrt(0.5 * (1.0 - pan_ac))
    gan_r = math.sqrt(0.5 * (1.0 + pan_ac))
    buf_l[i0:i1] += senal * gan_l
    buf_r[i0:i1] += senal * gan_r


def _mezclar_golpe_subgrave(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    t0: float,
    freq_ini: float,
    freq_fin: float,
    dur: float,
    amp: float,
    sr: int,
) -> None:
    """Sintetiza un pulso subgrave centrado para marcar cambios de fase y cierre."""
    i0 = int(round(t0 * sr))
    n = int(round(dur * sr))
    if i0 < 0 or i0 >= len(buf_l) or n <= 0:
        return
    i1 = min(i0 + n, len(buf_l))
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    freq_t = freq_fin + (freq_ini - freq_fin) * np.exp(-t * 24.0)
    fase = 2.0 * np.pi * np.cumsum(freq_t) / sr
    env = np.minimum(t / 0.006, 1.0) * np.exp(-t * (5.2 / max(dur, 0.14)))
    pulso = amp * env * (0.85 * np.sin(fase) + 0.15 * np.sin(2.0 * fase))
    buf_l[i0:i1] += pulso * 0.7071
    buf_r[i0:i1] += pulso * 0.7071


def _mezclar_colchon_armonico(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    t_ini: float,
    t_fin: float,
    freqs: List[float],
    amp: float,
    sr: int,
) -> None:
    """Superpone un colchón armónico estéreo con envolvente suave y modulación."""
    i0 = max(0, int(round(t_ini * sr)))
    i1 = min(len(buf_l), int(round(t_fin * sr)))
    if i1 <= i0 or not freqs:
        return
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    dur = (i1 - i0) / float(sr)
    ramp_in = min(0.55, dur * 0.24)
    ramp_out = min(0.75, dur * 0.28)

    env = np.ones_like(t)
    if ramp_in > 0.0:
        env *= np.minimum(t / ramp_in, 1.0)
    if ramp_out > 0.0:
        env *= np.minimum((dur - t) / ramp_out, 1.0)

    lfo = 1.0 + 0.07 * np.sin(2.0 * np.pi * 0.40 * t)
    n_voces = len(freqs)
    for k, f in enumerate(freqs):
        pan = -0.40 + 0.80 * (k / max(1, n_voces - 1)) if n_voces > 1 else 0.0
        gan_l = math.sqrt(0.5 * (1.0 - pan))
        gan_r = math.sqrt(0.5 * (1.0 + pan))
        voz = (
            0.70 * np.sin(2.0 * np.pi * f * t)
            + 0.18 * np.sin(2.0 * np.pi * 2.0 * f * t + 0.30 * k)
            + 0.12 * np.sin(2.0 * np.pi * 0.5 * f * t)
        )
        senal = (amp / n_voces) * env * lfo * voz
        buf_l[i0:i1] += senal * gan_l
        buf_r[i0:i1] += senal * gan_r


def _mezclar_chasquido_caballo(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    t0: float,
    amp: float,
    pan: float,
    sr: int,
    agudo: bool = False,
) -> None:
    """Genera un breve toque percusivo de ficha sobre madera al caer el caballo."""
    i0 = int(round(t0 * sr))
    n = int(round(0.055 * sr))
    if i0 < 0 or i0 >= len(buf_l) or n <= 0:
        return
    i1 = min(i0 + n, len(buf_l))
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    f_base = 590.0 if agudo else 360.0
    env = np.minimum(t / 0.002, 1.0) * np.exp(-t * 92.0)
    onda = 0.65 * np.sin(2.0 * np.pi * f_base * t) + 0.35 * np.sin(2.0 * np.pi * 2.4 * f_base * t)
    senal = amp * env * onda
    pan_ac = float(np.clip(pan, -1.0, 1.0))
    buf_l[i0:i1] += senal * math.sqrt(0.5 * (1.0 - pan_ac))
    buf_r[i0:i1] += senal * math.sqrt(0.5 * (1.0 + pan_ac))


def generar_musica_cc0(
    ruta_wav: Path,
    duracion_s: float = DURACION_VIDEO_S,
    sr: int = 44100,
) -> Path:
    """Genera la pista WAV estéreo CC0 1.0 de 45,0 s sincronizada con el vídeo."""
    if duracion_s <= 0.0 or sr < 8000:
        raise ValueError("La duración debe ser positiva y sr >= 8000 Hz.")

    total_muestras = int(round(duracion_s * sr))
    buf_l = np.zeros(total_muestras, dtype=np.float64)
    buf_r = np.zeros(total_muestras, dtype=np.float64)

    t_inicio = DURACION_CODIGO_S
    t_recorrido = t_inicio + DURACION_INICIO_S
    t_cierre = t_recorrido + DURACION_RECORRIDO_S
    t_tarjeta = t_cierre + DURACION_CIERRE_S

    # Progresión armónica original en Re menor / Fa mayor sincronizada por fase.
    acordes: Tuple[Tuple[float, float, List[int], float], ...] = (
        (0.0, 5.2, [-19, -12, -7, -4, 0], 0.21),
        (4.8, 10.2, [-17, -10, -5, -2, 3], 0.22),
        (9.8, 14.3, [-15, -8, -3, 0, 5], 0.25),
        (14.0, 21.5, [-19, -12, -7, -4, 0], 0.26),
        (21.1, 28.8, [-14, -7, -2, 2, 5], 0.28),
        (28.4, 36.2, [-12, -5, 0, 3, 7], 0.29),
        (35.8, 42.2, [-10, -3, 2, 5, 10], 0.30),
        (41.8, duracion_s, [-19, -12, -7, 0, 5], 0.24),
    )
    for t0, t1, notas, amp in acordes:
        _mezclar_colchon_armonico(buf_l, buf_r, t0, t1, [nota_hz(n) for n in notas], amp, sr)

    # 0–10 s: pulsos analíticos durante el desplazamiento de simulacion.py.
    escala_cod = (-7, -4, 0, 3, 5, 8, 10, 12)
    for paso in range(25):
        t_n = 0.25 + paso * 0.39
        semi = escala_cod[paso % len(escala_cod)]
        pan = -0.42 + 0.84 * ((paso % 5) / 4.0)
        _mezclar_pulso_arm(buf_l, buf_r, t_n, nota_hz(semi), 0.50, 0.072, pan, sr)

    # 10–14 s: presentación del tablero 8×8, Warnsdorff y grafo.
    _mezclar_golpe_subgrave(buf_l, buf_r, t_inicio, 124.0, 54.0, 0.40, 0.24, sr)
    for idx, semi in enumerate((-4, 0, 5, 8, 12, 15)):
        _mezclar_pulso_arm(
            buf_l,
            buf_r,
            t_inicio + 0.22 + idx * 0.58,
            nota_hz(semi),
            0.95,
            0.115,
            (idx - 2.5) * 0.20,
            sr,
        )

    # 14–36 s: 63 saltos en L del recorrido (14,0–34,6 s) + salto de cierre (34,6–36,0 s).
    _mezclar_golpe_subgrave(buf_l, buf_r, t_recorrido, 138.0, 55.0, 0.42, 0.26, sr)
    escala_rec = (-7, -2, 0, 5, 7, 8, 12, 15)
    dur_saltos = 20.6
    for salto_idx in range(63):
        t_salto = t_recorrido + ((salto_idx + 1) / 63.0) * dur_saltos
        pan = 0.58 * math.sin(salto_idx * 0.65)
        _mezclar_chasquido_caballo(
            buf_l,
            buf_r,
            t_salto,
            0.088,
            pan,
            sr,
            agudo=(salto_idx % 4 == 0),
        )
        if salto_idx % 2 == 0:
            semi = escala_rec[(salto_idx // 2) % len(escala_rec)]
            _mezclar_pulso_arm(buf_l, buf_r, t_salto, nota_hz(semi), 0.42, 0.082, -pan * 0.65, sr)
        if salto_idx % 8 == 0:
            _mezclar_golpe_subgrave(buf_l, buf_r, t_salto, 114.0, 52.0, 0.26, 0.14, sr)

    # Salto 64 de cierre (64 -> 1) destacado en t = 35,8 s.
    t_impacto_cierre = t_recorrido + 21.8
    _mezclar_golpe_subgrave(buf_l, buf_r, t_impacto_cierre, 165.0, 52.0, 0.55, 0.34, sr)
    _mezclar_chasquido_caballo(buf_l, buf_r, t_impacto_cierre, 0.13, 0.0, sr, agudo=True)
    for k, semi in enumerate((0, 5, 10, 14, 17)):
        _mezclar_pulso_arm(
            buf_l,
            buf_r,
            t_impacto_cierre + k * 0.09,
            nota_hz(semi),
            1.45,
            0.115,
            (k - 2) * 0.18,
            sr,
        )

    # 36–42 s: fase de cierre y resultados medidos.
    for k, semi in enumerate((-7, 0, 5, 9, 12, 17, 12, 5)):
        _mezclar_pulso_arm(
            buf_l,
            buf_r,
            t_cierre + 0.30 + k * 0.68,
            nota_hz(semi),
            1.30,
            0.105,
            -0.32 + 0.09 * k,
            sr,
        )

    # 42–45 s: cadencia en la tarjeta de suscripción.
    _mezclar_golpe_subgrave(buf_l, buf_r, t_tarjeta, 112.0, 50.0, 0.38, 0.20, sr)
    for k, semi in enumerate((-7, 0, 5, 12)):
        _mezclar_pulso_arm(
            buf_l,
            buf_r,
            t_tarjeta + 0.18 + k * 0.42,
            nota_hz(semi),
            1.70,
            0.11,
            (k - 1.5) * 0.24,
            sr,
        )

    fade_in = int(0.06 * sr)
    fade_out = int(0.65 * sr)
    buf_l[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    buf_r[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    buf_l[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
    buf_r[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    pico = max(float(np.max(np.abs(buf_l))), float(np.max(np.abs(buf_r))), 1e-9)
    escala = 0.86 / pico
    pcm_l = np.clip(np.round(buf_l * escala * 32767.0), -32768, 32767).astype("<i2")
    pcm_r = np.clip(np.round(buf_r * escala * 32767.0), -32768, 32767).astype("<i2")

    intercalado = np.empty(total_muestras * 2, dtype="<i2")
    intercalado[0::2] = pcm_l
    intercalado[1::2] = pcm_r

    ruta_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(ruta_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(intercalado.tobytes())

    return ruta_wav


if __name__ == "__main__":
    salida = Path("/tmp/ajedrez_recorrido_caballo_preview.wav")
    generar_musica_cc0(salida)
    print(f"Audio CC0 generado en {salida} ({LICENCIA_AUDIO})")
