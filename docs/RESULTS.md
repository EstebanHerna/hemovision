# Resultados (validacion del pipeline sobre datos sinteticos)

> **Aviso importante.** Todas las cifras de este documento provienen de **datos
> sinteticos generados por computador**, no de hemocultivos reales. Sirven
> unicamente para **validar que el pipeline de procesamiento y clasificacion
> funciona de principio a fin**. **No son evidencia de desempeno clinico** ni de
> capacidad diagnostica. La captura real en laboratorio con cepas ATCC es la
> Fase 1 del proyecto y esta **pendiente** (ver
> [phase1_protocol.md](phase1_protocol.md)).

## Que se evaluo

Se generaron 40 series temporales sinteticas de frascos: 20 con crecimiento
(turbidez que sube segun una curva logistica desde un punto de inicio aleatorio,
con ruido) y 20 controles (turbidez plana con ruido). Cada serie se resume en
cuatro variables por frasco y se clasifica como crecimiento o control.

- Reproducible con: `python scripts/generate_synthetic_series.py`
- Modelo entrenado con: `python -m hemovision.training.train_baseline`

## Metricas obtenidas

Evaluacion sobre un conjunto de prueba separado (validacion cruzada estratificada
y particion 70/30 con estratificacion):

| Modelo | Exactitud | Precision | Sensibilidad | F1 |
| ------ | --------- | --------- | ------------ | -- |
| Random Forest (particion 70/30) | 1.000 | 1.000 | 1.000 | 1.000 |
| SVM (RBF, particion 70/30) | 1.000 | 1.000 | 1.000 | 1.000 |
| Random Forest (5-fold, media) | 1.000 (desv. 0.000) | - | - | - |

Matriz de confusion (Random Forest, 12 frascos de prueba):

|                | Predicho control | Predicho crecimiento |
| -------------- | ---------------- | -------------------- |
| **Real control**     | 6 | 0 |
| **Real crecimiento** | 0 | 6 |

Importancia relativa de las variables (Random Forest):

| Variable | Importancia |
| -------- | ----------- |
| Varianza maxima de intensidad | 0.32 |
| Pendiente de turbidez | 0.29 |
| Delta acumulado de turbidez | 0.28 |
| Frame de inicio (deteccion sigma) | 0.11 |

## Como interpretar estos numeros

La exactitud de 1.000 **es esperable y no impresionante**: las dos clases
sinteticas fueron construidas para ser distinguibles (una sube de turbidez, la
otra no), asi que cualquier clasificador razonable las separa. Lo que estas
cifras demuestran es concreto y limitado:

- Las variables opticas se calculan correctamente a partir de la serie.
- La deteccion de inicio por separacion de la linea base (sigma) funciona.
- El clasificador se entrena, se evalua y produce una prediccion con
  probabilidad, de extremo a extremo, sin errores.

Lo que **no** demuestran:

- Que el sistema distinga crecimiento real en un hemocultivo.
- Que la senal optica anticipe el tiempo de positividad del equipo automatizado.
- Ninguna metrica clinica (sensibilidad/especificidad diagnostica real).

## Siguiente paso

La Fase 1 reemplazara los datos sinteticos por capturas reales de cepas ATCC en
caldo, manteniendo exactamente el mismo esquema de columnas para que el pipeline
no cambie. El protocolo esta en [phase1_protocol.md](phase1_protocol.md) y la
conversion de fotos reales al formato del dataset ya esta preparada en
`scripts/import_lab_capture.py`.
