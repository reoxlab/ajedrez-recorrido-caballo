# SPEC — ajedrez-recorrido-caballo (el recorrido del caballo)

## Fuente (solo interna, NO en vídeo ni texto de publicación)
- mathswithmuza, IG `DgiL0ubRg5T`, 2026-12-04. Reel
  «The Knight's Tour», verificado en pantalla 2026-12-07
  20:41–20:53: ~26,6 s, fondo negro, título «Will it Visit
  Every Square», tablero 8×8 verde/crema sin números, caballo
  negro en saltos en L dejando línea negra, casillas visitadas
  en rojo, barra de progreso + «Squares visited: N» de 1 a 64,
  sin pantalla final, en bucle. Recorrido CERRADO: empieza en
  la esquina inferior izquierda y la casilla 64 queda a un
  salto de la inicial. La regla de Warnsdorff y la teoría de
  grafos solo aparecen en el pie, no en el vídeo.
- 11.º vídeo del paquete de ajedrez de Reox Lab (día único
  dom 28 feb 2027): NO es una batalla entre piezas, es un
  rompecabezas; cierra el día a las 19:00, tras rey-dama
  (18:00). Aprobado por Francisco el 2026-12-07 20:58
  («Sí, agrégalo al paquete»).

## Qué se construye
Recorrido del caballo en Magi con Python: un caballo visita
las 64 casillas de un tablero 8×8 exactamente una vez, con
movimientos en L, y vuelve a la casilla inicial en un salto
(recorrido cerrado). Búsqueda con la regla de Warnsdorff
(mover a la casilla con menos movimientos siguientes
disponibles); si Warnsdorff no cierra desde la esquina
inferior izquierda (como el original), probar otras esquinas
y registrar la usada. Sin forzar el recorrido: se muestra el
que salga de la búsqueda, con su casilla inicial y final
medidas.

- **Tablero**: 8×8, casillas verdes y crema (como el
  original), sin números ni coordenadas.
- **Caballo**: negro, saltos en L, línea negra que traza el
  recorrido; cada casilla visitada se vuelve roja.
- **Progreso**: barra que se llena de rojo en proporción a
  las casillas visitadas + contador «Casillas visitadas: N»
  de 1 a 64, en vivo.
- **Cierre**: el salto final de la casilla 64 a la 1 se
  muestra destacado (línea que cierra el circuito).
- **Regla de Warnsdorff**: explicada en pantalla en español
  (mover a la casilla con menos salidas), con el grafo
  mencionado en una línea (cada casilla un vértice, cada
  salto legal una arista, el recorrido es un ciclo
  hamiltoniano).
- Sin narración genérica. Audio propio CC0 1.0 documentado.
- Todo en español y unidades métricas (no aplica).
- Sin leyenda de crédito al autor original en vídeo ni texto.
  La fuente queda solo en este SPEC y en el README interno.

## Vídeo
- 45,0 s, 1080×1920, 30 fps, H.264 + AAC.
- Panel con el código Python COMPLETO al inicio
  (`simulacion.py`), con desplazamiento por el archivo real.
- Logo v2 circuito dorado visible en la cabecera.
- «Simulado con Python» abajo.
- Tarjeta de suscripción solo al final («Ciencia y tecnología
  sin humo» + @reoxlab).
- Fases: 0–10 s código; 10–14 s el tablero y las reglas;
  14–36 s el recorrido con el contador en vivo; 36–42 s el
  cierre y los medidos; 42–45 s tarjeta.

## Máquina y cola
- Magi, Python. **Construye agy** (modelo Hydrogen High,
  cuenta rixuko; en reoxforlife SOLO Claude, nunca GPT).
- Lanzador: `~/workspace/ajedrez-recorrido-caballo-agy-launch.sh`
  (puerta: carga < 4, ningún agy corriendo, y vídeo anterior
  existente; espera máxima 6 h).
- Posición en cola Magi: 27.ª, detrás de ajedrez-rey-dama.
  El build espera el vídeo de `ajedrez-rey-dama`.
- Repos: Gitea privado `fpena/ajedrez-recorrido-caballo`,
  rama `dev`; GitHub público `reoxlab/ajedrez-recorrido-caballo`.
  Espejo tras verificar.

## Publicación
- **Dom 28 feb 2027 19:00 CST**, cinco redes: Facebook,
  Instagram, Threads, YouTube y X. Día único del ajedrez:
  los 11 vídeos salen ese día (09:00–19:00), por orden de
  Francisco 2026-12-07 18:18 y 20:58.
- Programar FB/YT/X el dom 31 ene 2027 21:30.
- Texto de publicación:
  `~/workspace/reoxlab/ajedrez-recorrido-caballo-texto-publicacion.md`
  (BORRADOR hasta medir).
- X: texto corto de 280 caracteres como máximo (el texto
  completo no cabe); publicar por navegador del dispositivo,
  la nube da 403.

## Tests (10)
1. Tablero 8×8, 64 casillas.
2. Caballo: solo saltos en L legales; 64 casillas visitadas
   exactamente una vez (sin repeticiones).
3. Recorrido cerrado: la casilla 64 está a un salto legal de
   la casilla 1 (verificado por el código, no a ojo).
4. Búsqueda con la regla de Warnsdorff; casilla inicial y
   final medidas y registradas.
5. Barra de progreso y contador «Casillas visitadas: N»
   sincronizados con el recorrido (1 a 64).
6. Colores: tablero verde/crema, caballo negro, línea negra,
   casillas visitadas rojas.
7. Salto de cierre destacado en pantalla.
8. Regla de Warnsdorff explicada en español en pantalla.
9. Vídeo 45,0 s, 1080×1920, 30 fps, con audio real; panel con
   código completo, logo v2 y «Simulado con Python» visibles
   en fotogramas leídos.
10. Texto de publicación actualizado con los medidos, sin
    BORRADOR y sin leyenda de crédito.
