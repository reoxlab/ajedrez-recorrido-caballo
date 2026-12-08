# El recorrido del caballo en 8×8

¿Puede un caballo visitar las 64 casillas de un tablero de ajedrez sin repetir ninguna y volver a la casilla inicial en el último salto?

El algoritmo aplica la regla de Warnsdorff: en cada salto en L se mueve a la casilla disponible con menos salidas siguientes. En teoría de grafos, cada casilla es un vértice (64), cada salto legal es una arista (168) y el recorrido cerrado es un ciclo hamiltoniano.

Con la semilla base 42 desde la esquina inferior izquierda (a1), el recorrido quedó abierto tras visitar las 64 casillas. Al probar las demás esquinas sin forzar la ruta, la búsqueda cerró el circuito en la semilla 52 tras 44 intentos:

| Medida | Resultado |
| --- | --- |
| Tablero y grafo | 8×8 · 64 vértices · 168 aristas |
| Casilla inicial (1) | h8 (esquina superior derecha) |
| Casilla final (64) | f7 |
| Salto de cierre | f7 → h8 (1 salto legal en L) |
| Casillas visitadas | 64 / 64 sin repeticiones |

Simulado con Python. Audio propio CC0 1.0.

Ciencia y tecnología sin humo · @reoxlab

#ReoxLab #Ajedrez #Python #Matemáticas #TeoríaDeGrafos

## X

Recorrido cerrado del caballo en 8×8 con la regla de Warnsdorff (ciclo hamiltoniano de 64 vértices y 168 aristas). Desde a1 (semilla 42) quedó abierto; probando esquinas cerró en h8 → f7 → h8 (semilla 52, 44 intentos). Simulado con Python. #ReoxLab
