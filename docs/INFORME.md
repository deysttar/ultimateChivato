# Informe técnico · Examen por webcam

Ander · Byron — Sistemas de Aprendizaje Automático, Ud. 5 — CEBANC, curso 2026–2027

## Resumen

**Código, vídeo de ejemplo y fotogramas:** [github.com/deysttar/ultimateChivato](https://github.com/deysttar/ultimateChivato)

La webcam del portátil graba un examen y el sistema señala momentos que el profesor debería revisar: un móvil, auriculares, un papel, la cabeza girada, alguien que habla o un puesto vacío. No decide si alguien ha copiado.

Hemos ajustado YOLO11n con grabaciones propias y lo hemos combinado con YOLO11-pose, una medida del movimiento de la boca y una regla temporal. Todo funciona en directo en una web, «Vigía», en un portátil sin GPU.

- **Lo que está demostrado.** El modelo ajustado detecta bien los auriculares en la sesión de validación (AP50 de 0,98), algo que el modelo de partida no puede hacer. En un vídeo de 14 minutos, la regla temporal reduce los avisos de 188 a 27.
- **Lo que no está demostrado.** La validación tiene solo 5 cajas de móvil y ninguna de papel, y no hay conjunto de test. No sabemos cómo se comporta el sistema con otra persona, otro sitio u otra luz.

Lo que no llegamos a hacer está en los apartados 12 y 13.

## 1. Problema y alcance

- **Modalidad principal:** cámara en directo. También se pueden analizar vídeos grabados.
- **Qué entra:** el vídeo de la webcam del alumno.
- **Qué se detecta:** `movil`, `auriculares` y `papel` con un modelo ajustado; `mirada` y `ausente` con YOLO11-pose; `hablar` con el movimiento de la boca, sin audio.
- **En qué condiciones:** webcam de portátil, objetos pequeños o tapados por la mano y compañeros que pasan por detrás. Todo lo grabado hasta ahora es en un aula con luz fluorescente.
- **Quién lo usa y para qué:** el profesor recibe una lista de incidencias con el instante, la duración y una captura, y decide qué revisar sin ver el vídeo entero.
- **Error de mayor impacto:** el **falso aviso**, porque señala a un alumno que no ha hecho nada. Por eso hay una duración mínima, un nivel «dudoso» y una revisión humana obligatoria.

**Medida de éxito**, fijada en el plan del proyecto:

| Objetivo | Estado |
|---|---|
| Al menos el 80 % de las incidencias reales generan aviso | Sin medir: faltan incidencias anotadas a mano |
| Como máximo 1 falso aviso cada 10 min de examen normal | Sin medir, por el mismo motivo |
| Al menos 10 FPS en un portátil sin GPU | Casi: entre 9,6 y 9,9 FPS reales (apartado 7) |
| P, R y AP50 por clase en test | No se cumple: no hay test. Hay datos de validación (apartado 6) |

**Fuera del alcance:** identificar personas, interpretar emociones, grabar audio y sancionar.

## 2. Hello World

Pasamos cuatro imágenes dos veces por YOLO11n preentrenado en COCO, sin ajustar: primero con una confianza mínima de 0,25 y después de 0,50. Tres son fotogramas propios de s03 y la cuarta es la imagen de ejemplo que incluye Ultralytics.

| Imagen | Escena | Cajas con 0,25 | Cajas con 0,50 | Móvil con 0,25 | Móvil con 0,50 |
|---|---|---|---|---|---|
| `movil_claro` | Sencilla: móvil bien visible | 5 | 5 | Sí (0,81) | Sí (0,81) |
| `movil_tapado` | Difícil: móvil tapado en parte por la mano | 5 | 3 | Sí (0,39) | **No** |
| `sin_movil` | Aula sin ningún móvil | 6 | 3 | No | No |
| `bus` | Calle con un autobús y personas | 5 | 5 | No | No |

![El móvil en las dos escenas, recortado](figuras/hello_world_movil.png)

Al subir el umbral desaparecen cinco cajas: el móvil tapado, tres pantallas (`tv`, entre 0,29 y 0,43) y un `laptop` dudoso (0,25). Las demás no cambian: el umbral no mueve las cajas, solo decide cuáles se muestran.

- **Un acierto:** en `movil_claro` detecta el móvil con 0,81 y la caja bien ajustada. Se ve entero y contrasta con la ropa.
- **Un fallo real:** en `movil_tapado`, con 0,50 el sistema **omite un móvil que está en la mano**. La causa probable es que los dedos tapan parte del aparato y la mano está movida. La consecuencia sería no señalar una incidencia real.
- **Umbral elegido:** los dos, con usos distintos. Con 0,50 se avisa, porque un falso aviso perjudica a un alumno; entre 0,25 y 0,50 se marca como «dudoso» para no perder casos como este. Es la regla que usa el proyecto (apartado 7).

Las imágenes con cajas, el CSV y el JSON se obtienen con `docs/hello_world/hello_world.py`, que repite los pasos del cuaderno `notebooks/00_hello_world.ipynb`. Las fotos están en esa misma carpeta: tres son de Ander y otra es un ejemplo de Ultralytics. En dos ejecuciones, cada imagen tardó unos 60 ms en CPU y las detecciones fueron idénticas.

Usamos imágenes propias y una de ejemplo de Ultralytics, no el lote común de clase.

## 3. Enfoques considerados

| Enfoque | Ventajas | Inconvenientes | Decisión |
|---|---|---|---|
| OpenCV clásico (color, contornos) | No necesita entrenamiento | Frágil con la luz; difícil separar un móvil de otro objeto rectangular | Descartado |
| Clasificar la imagen entera | Una sola etiqueta por fotograma | No dice qué objeto es ni dónde está, así que el profesor no puede comprobarlo | Descartado |
| YOLO11 (detección) | Rápido en CPU; se ajusta con pocos datos; COCO ya incluye `cell phone` | Sufre con objetos pequeños o tapados | **Elegido** para los objetos |
| RT-DETR | Alternativa basada en transformers | Modelo más pesado, y la demo corre en CPU | Opcional; no lo entrenamos |
| YOLO11-pose | Presencia y giro de cabeza sin etiquetar ni reconocer caras | Es una regla aproximada, sensible al ángulo | **Elegido** para `mirada` y `ausente` |
| Audio | Más directo para saber si alguien habla | Más intrusivo y fuera de la visión artificial | Descartado; se usa la boca |

Las razones para descartar OpenCV clásico, la clasificación y el audio son de diseño: no los hemos probado.

**Herramientas:** Ultralytics, porque reúne detección, pose y entrenamiento con la misma interfaz; OpenCV, para leer la cámara y los vídeos; Roboflow, para etiquetar en pareja y exportar; Google Colab, porque nuestro portátil no tiene GPU; MLflow, para registrar los experimentos, y FastAPI, para enviar fotogramas a un modelo que corre en el propio equipo. También hay una aplicación en Streamlit para vídeos ya grabados.

## 4. Datos

### 4.1 Grabaciones propias

| Sesión | Fecha | Duración | Imágenes | Sin objetos | `movil` | `auriculares` | `papel` | Partición |
|---|---|---|---|---|---|---|---|---|
| s01 | 09/12/2026 | 14 min | 328 | 89 | 5 | 237 | 0 | validación |
| s02 | 09/12/2026 | 36 min | 638 | 338 | 57 | 144 | 117 | train |
| s03 | 14/12/2026 | 18 min | 1298 | 353 | 680 | 12 | 267 | train |

Las tres se grabaron en un aula con luz fluorescente. Las cifras se han recontado con el código del proyecto sobre las exportaciones de Roboflow. En s01 y s03 la persona examinada es Ander. La ficha de s02 anota jersey marrón al inicio y camiseta blanca después.

Los fotogramas se extraen de los vídeos descartando los casi idénticos. `data/sesiones.csv` contiene además filas de s04 a s08, que son grabaciones **planificadas** y no existen todavía.

### 4.2 Etiquetado

Se etiqueta todo objeto visible de las tres clases, con la caja ajustada a la parte que se ve, aunque esté encima de la mesa. El estuche de los auriculares cuenta como `auriculares`. Calculadoras, bolígrafos, botellas o la mano en la cara no se etiquetan: son negativos difíciles.

El etiquetado se hizo en Roboflow con ayuda automática. En s03, `movil` se preetiquetó con nuestro primer modelo y con el de COCO, y el papel se marcó a mano. Esto ahorra tiempo, pero tiene un riesgo: el modelo nuevo puede heredar errores del anterior.

**Negativos y casos difíciles.** De las 2264 imágenes propias, 780 (el 34 %) no contienen ninguno de los tres objetos y enseñan al modelo cuándo no debe avisar. Entre los casos difíciles hay móviles tapados por la mano, objetos movidos o muy cerca de la cámara y compañeros al fondo con sus propios objetos.

Al convertir las exportaciones se quitaron cajas repetidas sobre un mismo objeto: 53 en s02 y 495 en s03.

Byron revisó las etiquetas a mano, al menos todas las dudosas. No llevamos un registro de cuántas corrigió.

![Ejemplos de etiquetas: contenido de la caja por clase y partición](figuras/ejemplos_etiquetas.png)

### 4.3 Datos sintéticos

Para dar variedad sin volver a etiquetar se generaron **1200 imágenes**, solo para train y solo a partir de s02 y s03 (`src/sintetico.py`):

- **Objetos pegados:** 558 móviles, 142 auriculares y 572 papeles recortados de imágenes reales y colocados en otras, con otro tamaño, inclinación y brillo.
- **Otros colores:** móviles y auriculares recoloreados para simular otros modelos.
- **Geometría:** espejo, giros de hasta 15°, acercar, alejar y combinaciones.
- **Luz y cámara:** poca o mucha luz, contraluz, tono, contraste, ruido, desenfoque, movimiento y baja resolución.

En total contienen 955 cajas de `movil`, 217 de `auriculares` y 725 de `papel`; 148 imágenes no tienen objetos. **Su límite es claro:** repiten las mismas personas, el mismo tipo de aula y los mismos objetos. No sustituyen a grabar sesiones nuevas.

### 4.4 Particiones por sesión

Cada sesión va entera a una sola partición. Dos fotogramas seguidos son casi la misma foto, y repartirlos al azar pondría esa foto a la vez en train y en validación, con métricas infladas. El código comprueba que ninguna sesión esté en dos particiones y que los sintéticos solo estén en train; al repetir la comprobación entre sesiones no aparece fuga.

![Cajas por clase y partición](figuras/cajas_por_particion.png)

El reparto tiene cuatro problemas:

1. **La validación está muy descompensada.** De sus 242 cajas, 237 son de auriculares. Las 5 de móvil salen de solo dos momentos del vídeo.
2. **`papel` no está etiquetado en s01.** La exportación ni siquiera incluye esa clase, aunque en el vídeo sí aparece una hoja (apartado 8).
3. **No hay test.** Además, s01 y s02 son del mismo día, y Ander aparece tanto en train (s03) como en validación (s01).

4. **s03 entró dos veces en el entrenamiento.** En la carpeta de datos de Colab estaban la exportación revisada y también el zip preetiquetado, sin revisar. Por eso los modelos del 15/12 se entrenaron con 3234 imágenes propias y no con 1936. La segunda copia no tiene papel marcado y solo 464 cajas de móvil, frente a 680, así que la misma imagen aparece con etiquetas contradictorias. No hay fuga, porque ambas copias están en train, pero puede haber empeorado los tres modelos.

## 5. Modelos y experimentos

| Experimento | Modelo | Datos de train | Qué se quería comprobar | Estado |
|---|---|---|---|---|
| `referencia_coco` | YOLO11n sin ajustar | — | Hasta dónde llega el modelo de partida | Medido |
| `ft_propios` | YOLO11n | Sesiones propias | Si aprende auriculares y papel y mejora el móvil | Medido, versiones del 14/12 y del 15/12 |
| `ft_propios_sinteticos` | YOLO11n | Propias y sintéticas | Si la variedad sintética ayuda | Medido, versión del 15/12 |
| `ft_propios_s` | YOLO11s | Sesiones propias | Si un modelo mayor ve mejor lo pequeño | Entrenado el 15/12, medido en Colab |
| `ft_rtdetr_propios` | RT-DETR | Sesiones propias | Si compensa un transformer en CPU | Opcional, no entrenado |

Configuración común: imágenes de 640 píxeles, lotes de 16, semilla 42, hasta 60 épocas y parada tras 15 sin mejorar.

Según el cuaderno ejecutado en Colab y la configuración guardada dentro de los pesos:

| | `ft_propios` 14/12 (`best.pt`) | `ft_propios` 15/12 | `ft_propios_sinteticos` | `ft_propios_s` |
|---|---|---|---|---|
| Modelo de partida | YOLO11n | YOLO11n | YOLO11n | YOLO11s |
| Sesiones de train | Solo s02 | s02 y s03 | s02 y s03 | s02 y s03 |
| Imágenes de train | 638 | 3234 | 3234 + 1200 sintéticas | 3234 |
| Etiquetas de `papel` | **Ninguna** | Sí | Sí | Sí |
| Giro y perspectiva | No | Sí | Sí | Sí |
| Épocas (la mejor) | 53 (38) | 60 (56) | 60 (50) | 59 (44) |

Los tres modelos del 15/12 comparten datos propios y configuración, así que se pueden comparar: `ft_propios` con `ft_propios_sinteticos` aísla el efecto de los sintéticos, y `ft_propios` con `ft_propios_s`, el del tamaño del modelo. El del 14/12 es una primera versión que **no aprendió papel**, porque esa clase aún no estaba en los datos.

## 6. Resultados en validación

### 6.1 Comparación

Medido sobre las 328 imágenes de s01. Precisión y recall usan una confianza mínima de 0,50, el valor que emplea el sistema para avisar.

| Modelo | Clase | Cajas reales | Aciertos | Falsos positivos | Precisión | Recall | AP50 |
|---|---|---|---|---|---|---|---|
| `referencia_coco` | `movil` | 5 | 0 | 2 | 0,00 | 0,00 | 0,02 |
| | `auriculares` | 237 | 0 | 0 | — | 0,00 | 0,00 |
| `ft_propios` 14/12 | `movil` | 5 | 0 | 0 | — | 0,00 | 0,43 |
| | `auriculares` | 237 | 223 | 1 | 1,00 | 0,94 | 0,98 |
| `ft_propios` 15/12 | `movil` | 5 | 3 | 0 | 1,00 | 0,60 | 0,80 |
| | `auriculares` | 237 | 168 | 0 | 1,00 | 0,71 | 0,97 |
| `ft_propios_sinteticos` | `movil` | 5 | 3 | 0 | 1,00 | 0,60 | 0,90 |
| | `auriculares` | 237 | 218 | 2 | 0,99 | 0,92 | 0,98 |

`papel` no aparece porque no hay ninguna caja real con la que comparar. `ft_propios_sinteticos` dio 5 detecciones de papel en s01 con esa confianza.

| Media de dos clases | Base | `ft_propios` 14/12 | `ft_propios` 15/12 | `ft_propios_sinteticos` | `ft_propios_s` |
|---|---|---|---|---|---|
| mAP50 (evaluador propio) | 0,01 | 0,71 | 0,89 | **0,94** | — |
| mAP50 (Ultralytics) | — | 0,71 | 0,85 | **0,92** | 0,79 |
| mAP50-95 (Ultralytics) | — | 0,40 | 0,51 | **0,56** | 0,48 |

«Base» es YOLO11n con COCO, sin ajustar. Los valores de Ultralytics coinciden, salvo milésimas, con los que Colab guardó en los pesos. Los de `ft_propios_s` son los de Colab: no hemos repetido la medida en local. El evaluador propio calcula el AP de forma algo distinta y es el único que admite el modelo de COCO.

![mAP50 por época](figuras/curva_map50.png)

### 6.2 Qué significan estos números

- **Auriculares:** el ajuste funciona. Se pasa de no detectar nada a un AP50 de 0,97 o más en todos los modelos ajustados. Es la misma persona con auriculares muy parecidos, así que con otros el resultado podría bajar.
- **Sintéticos:** con la misma configuración, el mAP50 sube de 0,85 a 0,92. En auriculares, con confianza de 0,50, se aciertan 218 de 237 en vez de 168. Es una señal a favor, pero no una prueba: el modelo del 14/12, sin sintéticos, ya acertaba 223, y solo hay un entrenamiento de cada uno.
- **YOLO11s:** no compensa. Empata en auriculares (AP50 de 0,98) y baja en móvil (0,59 frente a 0,74 de `ft_propios`), aunque esa diferencia depende de 5 cajas.
- **Móvil:** solo tiene **5 cajas** en validación. Acertar una más o una menos mueve el recall 20 puntos, así que no es una prueba.
- **Papel:** no se ha medido. El mAP50 es la media de dos clases, no de tres.
- **Optimismo:** la época y el umbral se miran sobre la misma sesión. Un test independiente daría, probablemente, valores más bajos.

### 6.3 Matriz de confusión

`ft_propios_sinteticos`, confianza mínima de 0,50 e IoU mínimo de 0,50:

| Predicho ↓ / Real → | `movil` | `auriculares` | `papel` | Sin objeto |
|---|---|---|---|---|
| `movil` | 2 | 0 | 0 | 1 |
| `auriculares` | 0 | 218 | 0 | 2 |
| `papel` | 2 | 0 | 0 | 3 |
| No detectado | 1 | 19 | 0 | — |

Aquí cada objeto real se empareja con una sola predicción, sea de la clase que sea. Por eso salen 2 móviles acertados y no 3: en uno de ellos el modelo propuso a la vez «papel» y «móvil», y «papel» tenía más confianza.

### 6.4 Elección del modelo y del umbral

El criterio se escribió antes de ver resultados: el mayor mAP50 entre los que alcancen 10 FPS en CPU. Lo cumple `ft_propios_sinteticos`, con unos 20 FPS sin pose. YOLO11s se queda en unos 10 FPS sin pose en el mismo portátil, medidos con esa arquitectura sin nuestros pesos; al añadir la pose bajaría del objetivo.

Sin embargo, `weights/best.pt`, el que la web carga por defecto, sigue siendo el `ft_propios` del 14 de diciembre, que no aprendió papel. **Para usar el sistema hay que elegir `ft_propios_sinteticos` en el selector.** La web permite elegir entre los dos y el modelo COCO de referencia.

| Confianza mínima (`ft_propios_sinteticos`) | Recall `movil` | Recall `auriculares` | Precisión `auriculares` |
|---|---|---|---|
| 0,25 | 0,80 | 0,95 | 0,96 |
| 0,35 | 0,80 | 0,95 | 0,98 |
| **0,50** | 0,60 | 0,92 | 0,99 |
| 0,65 | 0,40 | 0,83 | 0,99 |

Mantenemos 0,50 para avisar porque el error más grave es el falso aviso. Lo que queda entre 0,25 y 0,50 no se pierde: puede acabar como «dudoso».

### 6.5 Resultado en test

**No llegamos a evaluar en test.** Las tres sesiones grabadas se usaron para entrenar o validar, y medir sobre ellas daría un resultado inflado. Todos los números de este informe son de validación y pueden ser optimistas. Haría falta grabar a otra persona, en otro sitio y con otra luz, y evaluar una sola vez con el modelo y los parámetros ya elegidos.

## 7. Del fotograma al aviso

### 7.1 Señales

| Señal | Cómo se obtiene |
|---|---|
| `movil`, `auriculares`, `papel` | Detección del modelo ajustado en toda la imagen |
| `ausente` | Ninguna persona con confianza de al menos 0,50 |
| `mirada` | La nariz se separa del punto medio de los ojos al menos 0,35 veces la distancia entre ellos |
| `hablar` | La zona de la boca cambia más que la frente, en promedio durante 1 s |

La persona examinada es la que ocupa más superficie en la imagen. Las de fondo no se usan para `mirada`, `hablar` ni `ausente`. **Los objetos, en cambio, se buscan en toda la imagen**, de modo que un papel en manos de un compañero también cuenta. Existe una opción para exigir que el móvil esté cerca de la mano o la cara, pero está desactivada y no cubre papel ni auriculares.

### 7.2 Regla temporal

Una detección suelta no es una incidencia. El sistema agrupa las detecciones seguidas de un mismo tipo, tolera huecos de hasta 0,6 s y mide en segundos reales, no en fotogramas.

| | `movil` | `auriculares` | `papel` | `hablar` | `mirada` | `ausente` |
|---|---|---|---|---|---|---|
| Duración mínima (s) | 1,5 | 2 | 2 | 3 | 4 | 5 |

- **Aviso:** acumula la duración mínima con confianza de 0,50 o más.
- **Dudoso:** la racha dura lo suficiente, pero no acumula ese tiempo con confianza alta. Puede deberse a una confianza baja o a una detección intermitente.
- **Descartado:** no llega a la duración mínima.

Estos valores se fijaron a mano; no los hemos ajustado con vídeos anotados.

### 7.3 Prueba de la decisión: con y sin regla temporal

Pasamos el vídeo completo de s01 (14 min 20 s, 10 fotogramas por segundo) por `ft_propios_sinteticos`, la pose y la medida de la boca, y aplicamos las dos variantes a las mismas detecciones.

| Avisos en s01 | `hablar` | `mirada` | `auriculares` | `movil` | `papel` | `ausente` | **Total** | Dudosos |
|---|---|---|---|---|---|---|---|---|
| Sin regla temporal | 77 | 72 | 18 | 9 | 7 | 5 | **188** | 17 |
| Con regla temporal | 3 | 9 | 13 | 0 | 2 | 0 | **27** | 5 |

La regla quita el 86 % de los avisos y deja una lista que un profesor sí puede revisar. **También tiene un coste:** Ander enseña un móvil a la cámara hacia el minuto 4:20 y, con la regla, ese momento queda en dos «dudosos» y ningún aviso.

Esta prueba cuenta avisos, no aciertos. Sin incidencias anotadas no podemos dar el porcentaje detectado ni los falsos avisos cada 10 minutos.

### 7.4 Velocidad

| Prueba en portátil sin GPU | FPS reales | Latencia media | Latencia p95 |
|---|---|---|---|
| Webcam, 14/12, 147 s | 9,9 | 91 ms | 98 ms |
| Webcam, 14/12, 89 s | 9,6 | 91 ms | 100 ms |
| Webcam, 14/12, 182 s | 9,8 | 93 ms | 101 ms |

Las tres usan `best.pt` con pose y rozan el objetivo de 10 FPS sin alcanzarlo. El detector solo, sin pose, supera los 20 FPS en un Ryzen 5 7530U: la pose consume más o menos la mitad del tiempo. En la web, una prueba con vídeo dio unos 7–9 FPS.

## 8. Errores observados

Hemos revisado los errores de `ft_propios_sinteticos` en s01. No incluimos las imágenes porque aparecen personas.

| Momento | Qué ocurre | Causa probable | Consecuencia |
|---|---|---|---|
| 3:24 | Aviso de `papel` por una hoja que sostiene **otra persona** al fondo | Los objetos se buscan en toda la imagen | Se señala al alumno por algo que no es suyo: el error más grave |
| 2:54 | Aviso de `papel` durante 4 s sin ningún papel en los fotogramas revisados | Sin confirmar | Falso aviso |
| 4:28 | Un móvil muy cerca de la cámara se detecta a la vez como `papel` y `movil` | Superficie lisa y rectangular que llena la imagen | Motivo equivocado en el informe |
| 11:02 | Un móvil en la mano de alguien del fondo se detecta como `papel` | Muy pequeño y movido | Motivo equivocado y persona equivocada |
| 3:23 | Con confianza baja, una carpeta amarilla sale como `auriculares` y como `movil` | Objeto que no estaba entre los ejemplos | No llega a aviso |

De los 10 falsos positivos de auriculares con confianza de 0,25, 6 son una segunda caja sobre un auricular ya acertado. No crean avisos nuevos, porque el sistema solo mira la mejor detección de cada tipo.

El primer error muestra también un fallo de etiquetado: esa hoja era un papel real que s01 no tiene marcado.

## 9. Índice de riesgo

La web resume las incidencias en un porcentaje para ordenar qué exámenes revisar antes. **No es la probabilidad de que alguien haya copiado ni sirve como prueba.** Cada incidencia aporta:

`c = peso × (0,6 + 0,4 × min(1, duración / 10 s)) × (0,5 si es dudosa)`

y se combinan con `riesgo = 1 − Π(1 − c)`. El resultado es bajo por debajo de 25 %, medio hasta 60 % y alto a partir de ahí.

| | `movil` | `papel` | `auriculares` | `ausente` | `mirada` | `hablar` |
|---|---|---|---|---|---|---|
| Peso | 0,60 | 0,50 | 0,45 | 0,20 | 0,18 | 0,15 |

Por ejemplo, un móvil durante 5 s da un 48 %; un giro de cabeza de 5 s, un 14 %; tres giros iguales, un 37 %.

Los pesos están puestos a mano, sin calibrar, y la fórmula tiene dos debilidades comprobadas:

- **Se satura.** El índice nunca baja y crece con la duración del examen. Las 32 incidencias de s01, entre avisos y dudosos, dan un 100 %, y diez avisos de `hablar` de 4 s bastan para llegar al 70 %.
- **Cuenta varias veces lo mismo.** Llevar auriculares unos diez minutos seguidos generó 13 avisos, porque la detección se corta a ratos, y la fórmula los trata como hechos independientes.

Por eso siempre se muestra con sus motivos y capturas. Lo útil es el desglose, no el número.

## 10. Web en directo: Vigía

El navegador captura la webcam y envía cada fotograma, reducido a 640 píxeles de ancho, a un servidor FastAPI en el mismo portátil. El servidor aplica el modelo, la pose, la boca y la regla temporal. La pantalla muestra:

- el vídeo con las cajas y el estado de cada señal;
- una captura por cada aviso confirmado, con instante, duración y confianza;
- el índice de riesgo con sus motivos y una línea de tiempo;
- un selector de modelo, la sensibilidad y la opción de desactivar la pose;
- un **informe descargable** en HTML, con la advertencia de que no es una prueba de copia.

El servidor no guarda imágenes en disco: las capturas quedan en el navegador hasta que se descarga el informe. **La web no difumina las caras.** Esa función solo existe en el programa de webcam y en el análisis de vídeos grabados.

Hay además un modo de visualización que solo dibuja las cajas cuando salta un aviso y muestra como «Normal» las señales aún sin confirmar. Se activa con un atajo, sin un control visible, y no cambia la detección, los avisos ni el informe. Lo usamos en la demo y explicamos para qué sirve: que la persona examinada no vea en pantalla que se la está detectando hasta que el indicio es claro y salta el aviso. Oculta el estado de las señales, no la supervisión: en un examen real, el alumno tendría que saber de antemano que se le supervisa y cómo.

**Demo en clase.** Presentamos y defendimos el proyecto en clase con una demo en tiempo real. El detector se puede cambiar en la propia pantalla: los dos modelos ajustados o el COCO de referencia.

Lo que hemos visto al usar el sistema en directo, sin medirlo:

- **Acierto:** los auriculares se detectan bien desde el primer modelo y casi nunca fallan. El móvil se reconoce a veces incluso cuando solo asoma la parte superior por un lado de la imagen.
- **Fallo:** el móvil es irregular. Con teléfonos de otro color falla bastante. Es coherente con unos datos de train con pocos teléfonos distintos, y es la razón de recolorear móviles en los sintéticos (apartado 4.3).

## 11. Riesgo según el RIA, privacidad y consentimiento

### 11.1 Clasificación

**Alto riesgo.** El Reglamento (UE) 2024/1689 incluye en su [Anexo III, punto 3.d](https://ai-act-service-desk.ec.europa.eu/en/ai-act/annex-3), los sistemas destinados a vigilar y detectar comportamientos prohibidos de estudiantes durante los exámenes. Es nuestro caso de uso.

No lo consideramos una práctica prohibida del artículo 5, que veta, entre otras cosas, inferir emociones en centros educativos. El sistema detecta objetos y movimientos, y nunca interpreta un giro o un gesto como nervios o intención.

En julio de 2026 se publicó el Reglamento (UE) 2026/1744, que [aplaza al 2 de diciembre de 2027](https://www.cuatrecasas.com/en/global/intellectual-property/art/digital-omnibus-ai-has-been-published) la aplicación de las obligaciones para los sistemas del Anexo III. El plazo cambia; la clasificación, no.

### 11.2 Riesgos en un examen real

- Acusar a alguien por un falso aviso, o por un objeto de otra persona.
- Señalar más a quien tiene tics, una discapacidad o lee moviendo los labios.
- Funcionar peor según la piel, las gafas, el pelo, la luz o la cámara. No lo hemos medido.
- Que el porcentaje se tome por una prueba.
- Grabar a terceros y crear sensación de vigilancia.

### 11.3 Medidas

| Medida | ¿Está en el proyecto? |
|---|---|
| Decide el profesor, con la captura delante | Sí |
| Duración mínima y nivel «dudoso» | Sí |
| Sin reconocimiento facial, emociones ni audio | Sí |
| Registro de avisos | Sí en webcam y vídeo; en la web, solo si se descarga el informe |
| Difuminado de caras | Parcial: no en la web |
| Ignorar a las personas de fondo | Parcial: sí en pose y boca, no en objetos |
| Imágenes de compañeros fuera del repositorio público | Sí; solo se publica una muestra en la que aparece Ander |
| Consentimientos firmados | No |
| Evaluación de sesgos | No |
| Gestión de riesgos, documentación completa, evaluación de conformidad, registro e información a los alumnos | No; harían falta antes de un uso real |

### 11.4 Protección de datos

Las imágenes son datos personales. Hay una plantilla de consentimiento para quien aparece de fondo (`docs/consentimiento.pdf`), que permite aceptar, pedir que se difumine su imagen o pedir que se borre. El plazo máximo de conservación es el 30/06/2027.

- **No tenemos los consentimientos firmados:** la impresora no funcionaba y no llegamos a imprimir la plantilla. Como alternativa, el 28/12/2026 retiramos de la carpeta de trabajo **128 de los 2264 fotogramas**: 97 en los que se veía la cara de un compañero y 31 en los que se veía en parte y se le podría reconocer.
- **Qué queda:** en otros 101 solo asoma una franja de la cabeza o una nuca, y en muchos más, una manga o la espalda. Los hemos conservado. Es una revisión con detector y a ojo, y puede haber algún error.
- **Los modelos y resultados de este informe son anteriores a esa retirada:** se entrenaron y validaron con datos que incluían esos fotogramas. Hemos preparado los datos sin ellos, y sin las 50 imágenes sintéticas creadas a partir de ellos, pero no hemos vuelto a entrenar. Las copias originales, incluida la de Roboflow, aún están por borrar.
- **Qué se publica:** el repositorio incluye en `data/sample/` un vídeo de ejemplo de 113 segundos y 357 fotogramas etiquetados en los que solo aparece Ander. Las grabaciones completas y el resto de fotogramas no se publican, porque salen compañeros que no han firmado.
- La plantilla cubre solo a las personas de fondo. Falta un documento para quien se graba como examinado, si no es uno de los autores.

## 12. Limitaciones

1. **Pocas personas y un solo tipo de entorno.** Sospechamos que el modelo está sobreajustado a la cara, los auriculares y el sitio de Ander, y no tenemos datos para descartarlo.
2. **Sin test y con una validación que apenas mide el móvil y no mide el papel.**
3. **s03 se cargó dos veces al entrenar**, con etiquetas contradictorias (apartado 4.4).
4. **Los sintéticos repiten personas y fondos** de train.
5. **Los objetos de otras personas cuentan** como si fueran del alumno.
6. **La pose es aproximada.** Mide la cabeza, no los ojos: mirar de reojo no se detecta.
7. **`hablar` es la señal más débil.** Puede confundirse con masticar, bostezar o sonreír, y no detecta susurros sin mover los labios.
8. **Las incidencias están actuadas** y pueden ser más evidentes que las reales.
9. **Un papel permitido se detecta igual** que una chuleta.

## 13. Conclusiones y trabajo futuro

El proyecto demuestra que el flujo completo es viable en un portátil sin GPU: de la webcam a una lista de momentos con captura y motivo. El ajuste con pocas grabaciones propias basta para detectar los auriculares de nuestras sesiones, los sintéticos apuntan a una mejora en validación y la regla temporal es la decisión que más cambia la utilidad del sistema, al pasar de 188 avisos a 27.

No demuestra que esté listo para un examen real. Faltan datos de otras personas, un test y la medida que más importa: cuántas incidencias se detectan y cuántos avisos son falsos.

Por orden de importancia:

1. Grabar con otras personas, sitios y luces, con consentimiento, y reservar test.
2. Etiquetar el papel en s01 y equilibrar las clases en validación.
3. Anotar incidencias reales y ajustar con ellas los tiempos y umbrales.
4. Contar solo los objetos cercanos a la persona examinada.
5. Volver a entrenar sin las caras retiradas y sin la copia repetida de s03.
6. Unir avisos seguidos del mismo tipo y revisar la fórmula del índice.
7. Difuminar las caras de fondo en la web.
8. Estudiar datasets públicos, solo para train. No hemos usado ninguno.
9. Probar la exportación a ONNX para superar los 10 FPS.

## Anexo A. De dónde sale cada número

- **Hello World:** `docs/hello_world/`, ejecutado en local el 28/12/2026.
- **Recuentos:** exportaciones COCO de Roboflow de s01, s02 y s03, convertidas con `src/datos.py`. Los de sintéticos, del `informe.json` incluido en `sinteticos_syn.zip`.
- **Métricas:** `src/metricas.py` y la validación de Ultralytics (8.4.183), ejecutadas en local sobre s01 el 28/12/2026.
- **Entrenamientos:** configuración y curvas guardadas dentro de los `.pt`, y registros de Colab (`03_entrenamiento_validacion.ipynb` ejecutado y `results.csv` en Drive).
- **Regla temporal:** `src/avisos.py` y `configs/avisos.yaml` sobre el vídeo completo de s01.
- **Ejemplo ejecutable:** `data/sample/` contiene el vídeo, el comando y la salida que debe dar. Usa trozos de s01 y s02, así que enseña el funcionamiento y no mide el modelo.
- **FPS con webcam:** `outputs/sesion_*/rendimiento.json`. El dato de la web procede de una prueba anterior que no dejó registro.

## Anexo B. Correspondencia con la rúbrica

| Apartado | Evidencia | Dónde está | Estado |
|---|---|---|---|
| Hello World | Se puede ejecutar | Apartado 2 (script) | Hecho |
| | Imágenes y datos de detección | Apartado 2 (carpeta) | Hecho, con imágenes propias |
| | Compara dos umbrales | Apartado 2 | Hecho |
| | Explica un fallo real | Apartado 2 | Hecho |
| Recogida y etiquetado | Procedencia y recogida | Apartados 4.1 y 11.4 | Hecho; sin consentimientos |
| | Clases y etiquetas revisadas | Apartado 4.2 | Hecho; revisadas a mano |
| | Casos difíciles o negativos | Apartado 4.2 | Hecho |
| | Particiones sin fuga | Apartado 4.4 | Hecho |
| Pruebas y análisis | Medida de éxito | Apartado 1 | Hecho |
| | Referencia y mejora en validación | Apartado 6 | Hecho, con los límites del 6.2 |
| | Resultado en prueba reservada | Apartado 6.5 | **No hecho** |
| | Un error y su consecuencia | Apartado 8 | Hecho |
| Demo y stack | Flujo ejecutado en la demo | Apartado 10 | Hecho en clase, en tiempo real |
| | Salida útil para una acción | Apartados 7 y 10 | Hecho |
| | Herramientas justificadas | Apartado 3 | Hecho |
| | Decisión técnica verificada | Apartado 7.3 | Hecho |
| Presentación y defensa | Problema, resultados y limitación | Apartados 1, 6 y 12 | Presentado en clase |
| | Las dos personas justifican una decisión | Defensa oral | Defendido en clase |
