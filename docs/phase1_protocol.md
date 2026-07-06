# Protocolo experimental de la Fase 1 (diseno)

*Diseno del experimento controlado de captura real. Este documento es el plan;
la ejecucion requiere el laboratorio de microbiologia y se coordina con Paula
Becerra (microbiologia) y Farid (microbiologia experimental).*

## 1. Objetivo

Capturar imagenes reales de frascos con caldo inoculado con cepas de referencia
para (a) confirmar que las variables opticas del pipeline se comportan como en la
simulacion y (b) medir en cuantas horas la senal optica de crecimiento se separa
del control, contra una verdad de terreno de recuento de UFC.

## 2. Cepas ATCC

Dos cepas de crecimiento rapido, una Gram positiva y una Gram negativa, para
cubrir dos morfologias y velocidades tipicas de bacteriemia. Ajustable con Paula
segun disponibilidad del cepario.

| Cepa | Gram | ATCC sugerido |
| ---- | ---- | ------------- |
| Staphylococcus aureus | positiva | ATCC 25923 |
| Escherichia coli | negativa | ATCC 25922 |

## 3. Inoculo y grupos

- Inoculo estandarizado a **0.5 McFarland** y diluido a la concentracion objetivo
  (orden de 10-100 UFC/mL, a definir con Paula para simular bacteriemia baja).
- **Replicas:** minimo 3 frascos inoculados por cepa.
- **Controles:** minimo 3 frascos de caldo esteril no inoculado, fotografiados en
  paralelo para cuantificar la variabilidad de captura (linea base del ruido).

## 4. Medio, frasco e incubacion

- Caldo esteril transparente (p. ej. caldo tipo tripticasa de soya o el caldo de
  un frasco comercial de hemocultivo), volumen fijo por frasco (p. ej. 10 mL).
- Frasco que permita la captura optica externa (paredes transparentes).
- Incubacion a **37 C** dentro de una camara cerrada con **iluminacion LED difusa
  constante**, para eliminar variacion de luz ambiente entre fotos.

## 5. Sistema de captura

Camara fija (posicion, distancia y angulo constantes durante toda la corrida)
enfocada a la region del liquido. Parametros a fijar y documentar antes de
iniciar:

| Parametro | Especificacion |
| --------- | -------------- |
| Distancia camara-frasco | Fija, medida y registrada (p. ej. 20 cm) |
| Iluminacion | LED difusa constante, misma intensidad toda la corrida |
| Region de interes | Zona central del liquido, recorte fijo por frasco |
| Resolucion | Suficiente para llenar la ROI (>= 640x480 en la ROI) |
| Intervalo de captura | Cada 30-60 min |
| Ventana densa | Primeras 12-16 h de incubacion |
| Lectura adicional | Una foto a las 24 h |
| Duracion total | 24 h |

Punto de partida de referencia: el estudio piloto del "turbidimetro" que capturo
**fotografias horarias** de frascos inoculados con *E. coli* y estimo el
crecimiento a partir de la intensidad de imagen. *(Cita pendiente: agregar la
referencia bibliografica completa del estudio del turbidimetro que tiene el
equipo.)* Trabajos relacionados de monitoreo optico por imagen respaldan el
enfoque (Roca et al., 2015; Wang et al., 2020; Jacot et al., 2024).

## 6. Verdad de terreno

- En el experimento controlado: **subcultivo en agar y recuento de UFC** que
  confirma el crecimiento y su momento.
- En la fase clinica posterior: el **tiempo de positividad (TTP)** reportado por
  el equipo automatizado (BacT/ALERT o BACTEC).

## 7. Tabla de variables

| Variable | Definicion operacional | Escala | Como se reporta |
| -------- | ---------------------- | ------ | --------------- |
| Turbidez relativa | Caida de intensidad transmitida media respecto a t0 | continua | serie por frasco |
| Varianza de intensidad | Varianza de niveles de gris en la ROI | continua | serie por frasco |
| Contraste GLCM | Contraste de la matriz de co-ocurrencia | continua | serie por frasco |
| Cambio de tono (hue) | Desplazamiento del tono medio respecto a t0 | continua | serie por frasco |
| Frame de inicio | Primer frame con separacion >= 3 sigma del control | discreta | por frasco |
| Clase | crecimiento / control | binaria | por frasco |
| UFC | Recuento de colonias del subcultivo | conteo | verdad de terreno |

## 8. Formato de guardado (compatible con el pipeline)

Las imagenes se guardan **una carpeta por frasco**, con archivos ordenables por
tiempo:

```
data/raw/phase1/
  saureus_rep1/           # una carpeta por frasco
    0000.png              # ordenadas por instante de captura
    0001.png
    ...
  control_rep1/
    0000.png
    ...
```

La conversion a la tabla de datos usa `scripts/import_lab_capture.py`, que aplica
la **misma extraccion de variables opticas del pipeline** y escribe un CSV con
**exactamente las mismas columnas** que el dataset sintetico, de modo que el
entrenamiento y la evaluacion no cambian:

```
vial_id, frame, timestamp, turbidity, variance, glcm_contrast, hue_delta, class, onset_frame_true
```

`onset_frame_true` queda como `NaN` en la captura (el inicio real se establece
despues con el recuento de UFC / TTP). De esta forma, cuando exista el dato real,
reemplaza al sintetico sin tocar el esquema ni el codigo de clasificacion.

Comando de conversion por frasco:

```bash
python scripts/import_lab_capture.py data/raw/phase1/saureus_rep1 \
  --vial-id saureus_rep1 --label growth --interval-minutes 30 \
  --output data/processed/phase1/saureus_rep1.csv
```

## 9. Bioseguridad y etica

- Manejo de cepas ATCC en condiciones de bioseguridad nivel 2 (BSL-2) segun el
  reglamento del laboratorio.
- El paso a frascos comerciales y muestras de pacientes (Fase 2) requiere
  aprobacion del comite de etica institucional.

## 10. Cronograma sugerido

| Etapa | Duracion estimada |
| ----- | ----------------- |
| Montaje de camara e iluminacion, pruebas en vacio | 1 semana |
| Corridas por cepa (inoculo, captura 24 h, subcultivo) | 1-2 semanas |
| Conversion, entrenamiento y analisis | 1 semana |
