# HemoVision: notas para presentacion (una pagina)

*Guion breve para presentar el proyecto a una audiencia de microbiologia
clinica. Lenguaje no tecnico.*

## Que es

HemoVision es un sistema que **toma fotografias periodicas de un frasco de
hemocultivo** y analiza, con vision por computador, si aparecen senales visuales
tempranas de crecimiento bacteriano: aumento de turbidez (el caldo se enturbia a
medida que las bacterias se multiplican) y cambios de color del medio. La idea es
tener una **capa adicional de informacion, de bajo costo**, que acompane a los
equipos automatizados (BacT/ALERT, BACTEC), no que los reemplace.

## Por que importa la ventana de horas

El equipo automatizado marca el frasco como positivo cuando el CO2 producido por
las bacterias supera un umbral. Ese aviso llega, segun el microorganismo, entre
**9 y 22 horas**. Pero el crecimiento es gradual: antes de que se dispare la
alarma, ya hay cambios opticos en el medio. Si una senal visual permite
**sospechar el crecimiento algunas horas antes**, esa ventana tiene valor
clinico, porque en sepsis cada hora de retraso en el antibiotico adecuado se
asocia con mayor mortalidad. Trabajos previos han detectado crecimiento por
imagen desde las **4 horas** en hemocultivos positivos, lo que respalda que la
senal existe.

## Que se ha validado hasta ahora

Se construyo el **sistema completo de procesamiento**: extraccion de variables
opticas de cada foto, armado de la serie temporal por frasco, deteccion del
momento de inicio del crecimiento y clasificacion (crecimiento vs. control).
Todo esto se probo de extremo a extremo con **datos sinteticos** (series
generadas por computador con crecimiento conocido). Esa prueba confirma que **la
tuberia funciona y es reproducible**, pero **no** es evidencia clinica: los datos
no son de hemocultivos reales.

## Que falta (y es lo honesto decirlo)

Falta la parte experimental: **capturar imagenes reales** de cepas de referencia
(ATCC) en el laboratorio de microbiologia, con iluminacion controlada, y comparar
la senal optica temprana contra el resultado del equipo automatizado. Ese es el
diseno de la Fase 1, ya redactado, listo para ejecutar con el laboratorio y con
Paula. El codigo esta preparado para recibir ese dato real sin cambios.

## Mensaje de una linea

*Ya tenemos el "cerebro" de analisis funcionando y validado sobre datos
simulados; el siguiente paso es alimentarlo con fotografias reales de frascos en
el laboratorio para medir si de verdad anticipa la positividad.*
