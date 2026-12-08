# El recorrido del caballo (tablero 8×8)

Se busca un recorrido cerrado del caballo sobre un tablero de 8×8 casillas: el caballo parte de una esquina, visita las 64 casillas exactamente una vez mediante saltos legales en L y vuelve a la casilla inicial en un último salto (ciclo hamiltoniano en el grafo del caballo de 64 vértices y 168 aristas).

La búsqueda utiliza la regla heurística de Warnsdorff: en cada paso se elige la casilla aún no visitada que ofrece menos movimientos siguientes disponibles. Cuando la búsqueda desde la esquina inferior izquierda (`a1`) con la semilla base `42` completa las 64 casillas sin cerrar el circuito, el programa explora las demás esquinas del tablero sin forzar el recorrido y registra el primer ciclo cerrado hallado: inicio en la esquina superior derecha (`h8`), fin en `f7`, cerrado mediante el salto final `f7 → h8`, en la semilla `52` tras `44` intentos.

## Ejecución en Magi

Se requiere Python con las dependencias de `requirements.txt`, DejaVu Fonts y FFmpeg con `libx264` y AAC.

```bash
python3 simulacion.py
python3 render.py
python3 -m pytest -q
```

Se genera `video/ajedrez-recorrido-caballo-9x16-v100.mp4` en H.264 y AAC, a 1080×1920 y 30 fotogramas por segundo (45,0 s). En los primeros diez segundos se recorre el archivo real `simulacion.py`. El tablero 8×8 inicial y las reglas se muestran de 10 a 14 s, el recorrido con la barra roja y el contador «Casillas visitadas: N» (1 a 64) de 14 a 36 s, el cierre destacado y los medidos de 36 a 42 s y la tarjeta de suscripción de 42 a 45 s.

La pista instrumental se sintetiza en `audio.py` para este vídeo, sin muestras externas. Se dedica al dominio público bajo [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).

## Referencia interna de la serie

mathswithmuza, reel de Instagram `DgiL0ubRg5T`, 4 de diciembre de 2026 («The Knight's Tour», 11.º vídeo del paquete de ajedrez de Reox Lab). Esta referencia es exclusivamente interna y no aparece en el vídeo ni en el texto de publicación.
