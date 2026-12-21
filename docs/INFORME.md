# Informe técnico · Examen por webcam

Ander · Byron — Sistemas de Aprendizaje Automático, Ud. 5 — CEBANC, curso 2026–2027

> Plantilla: los huecos _en cursiva_ se rellenan con los resultados de los notebooks. Las figuras y tablas citadas se generan automáticamente en `docs/`.

## 1. Problema

- **Qué entra:** el vídeo de la webcam del portátil del alumno durante un examen (en directo o grabado).
- **Qué detectamos:** `movil`, `auriculares` y `papel` (modelo ajustado); `mirada` y `ausente` (YOLO11-pose); `hablar` (movimiento de la boca, sin audio).
- **En qué condiciones:** webcam de portátil, aula y casa, luz fluorescente y natural, objetos pequeños y tapados por la mano, compañeros que pasan por detrás.
- **Quién usa el resultado y qué decisión permite:** el profesor recibe una lista de incidencias con el segundo, la duración y un clip, y decide qué revisar. No tiene que ver el vídeo entero.
- **Error de mayor impacto:** el **falso aviso**, porque señala a un alumno que no ha hecho nada. Por eso hay regla temporal, umbral alto, una categoría «dudoso» separada y la decisión final siempre es humana.
- **Medida de éxito:** ≥ 80 % de las incidencias reales generan aviso, ≤ 1 falso aviso cada 10 min de examen normal, ≥ 10 FPS en un portátil sin GPU, y P, R y AP50 por clase en test.

## 2. Tipo de solución y enfoques considerados

| Enfoque | Ventajas | Inconvenientes | Decisión |
|---|---|---|---|
| OpenCV clásico (color, contornos) | Sin entrenamiento | No distingue un móvil de una calculadora; frágil con la luz | Descartado |
| Clasificación de imagen (trampa / normal) | Una etiqueta por fotograma | No dice **qué** ni dónde; el profesor no puede comprobarlo | Descartado |
| YOLO11 (detección) | Rápido en CPU; ajustable con pocos datos; COCO ya trae `cell phone` | Objetos pequeños o tapados | **Elegido** para móvil, auriculares y papel |
| RT-DETR | Buen recall con objetos pequeños | Más lento en CPU | Comparado en validación (opcional) |
| YOLO11-pose | Presencia y giro de cabeza sin reconocer caras ni etiquetar | Heurística sensible al ángulo | **Elegido** para mirada y ausente |
| Audio (detección de voz) | Fiable para hablar | Graba audio: más intrusivo y fuera de YOLO | Descartado: usamos el movimiento de la boca |

Herramientas: Ultralytics, OpenCV y Pillow, Roboflow (etiquetado y datasets públicos), Google Colab (GPU), MLflow (experimentos), Streamlit (demo), imageio-ffmpeg (vídeo H.264).

## 3. Datos

Resumen de `DATASET.md`: _N_ sesiones propias (s01 y s02 en el aula el 09/12/2026, más _…_), _N_ imágenes propias + _N_ sintéticas (solo train), instancias _movil N · auriculares N · papel N_, _x_ % negativos. Partición por sesión: train _s01–s05 + sintéticos_, val _s06_, test _s07–s08_.

Figuras: `docs/recuento_dataset.png`, `docs/muestra_etiquetas.png`.

## 4. Referencia e hipótesis

- **Referencia:** YOLO11n preentrenado en COCO, sin entrenar. Solo conoce `cell phone` → `movil`, así que su AP en `auriculares` y `papel` es 0.
- **H1:** el ajuste con nuestras grabaciones (`ft_propios`) aprende auriculares y papel y mejora el recall del móvil.
- **H2:** añadir datos sintéticos (`ft_propios_sinteticos`: objetos pegados y otras luces y webcams) mejora el recall en las clases con pocos ejemplos y con condiciones que no están en train.
- **H2b:** un modelo más grande (`ft_propios_s`) detecta mejor objetos pequeños, pero puede no llegar a 10 FPS en CPU.
- **H3:** la regla temporal reduce los falsos avisos sin perder incidencias reales.
- **H4:** detectar hablar por la boca añade incidencias reales con pocos falsos avisos (si no, se descarta).

## 5. Comparación en validación

`docs/comparacion_validacion.csv` · `docs/comparacion_validacion.png`

| Experimento | P | R | mAP50 | AP50 movil | AP50 auriculares | AP50 papel | FPS (CPU) |
|---|---|---|---|---|---|---|---|
| referencia_coco | | | | | 0 | 0 | |
| ft_propios | | | | | | | |
| ft_propios_sinteticos | | | | | | | |
| ft_propios_s (YOLO11s) | | | | | | | |
| ft_rtdetr_propios (opcional) | | | | | | | |

Criterio fijado antes de ver los números: mayor mAP50 entre los que llegan a 10 FPS en CPU. Modelo elegido: _…_. Umbral `conf_alto` = _…_ (`docs/umbral_validacion.png`).

Decisiones del sistema (`docs/decisiones_validacion.csv`, `docs/pose_barrido_val.csv`):

| Variante (validación) | Recall de incidencias | Falsos / 10 min |
|---|---|---|
| Sin regla temporal | | |
| Con regla temporal | | |
| Con regla, sin hablar | | |
| Con regla, móvil solo en la mano | | |

Parámetros elegidos: `min_segundos` = _…_, `mirada_umbral` = _…_, `habla_umbral` = _…_.

Registro de experimentos: MLflow (`mlruns/`, experimento `examen-webcam`).

## 6. Resultado en test (evaluación única)

Imágenes de test: _N_ (`docs/resultados_test.csv`). mAP50-95 (Ultralytics): _…_

| Clase | P | R | AP50 |
|---|---|---|---|
| movil | | | |
| auriculares | | | |
| papel | | | |
| **media** | | | mAP50 = |

**Caso de uso** (`docs/eventos_test_resultado.csv`, `docs/incidencias_por_video_test.csv`):

| Sistema | Incidencias reales | Detectadas | Recall | Falsos avisos | Falsos / 10 min |
|---|---|---|---|---|---|
| Con regla temporal | | | | | |
| Sin regla temporal | | | | | |

¿Cumple el objetivo? _…_

**Rendimiento en directo** (_portátil, CPU_): _N_ FPS reales, latencia del modelo _N_ ms (p95 _N_ ms) → `outputs/sesion_*/rendimiento.json`. Prueba previa con el modelo COCO + pose sobre 1 min de s02: 9,4 FPS del modelo, 106 ms de media.

## 7. Errores ilustrados

`docs/errores_test.png`, `docs/errores/`

| Imagen | Error | Causa probable | Consecuencia |
|---|---|---|---|
| | | | |

## 8. Integración

`src/analizador.py` es el mismo núcleo para la webcam (`src/webcam.py`) y para vídeos (`src/procesar_video.py`, `app/app.py`):

1. Por fotograma, el detector encuentra los objetos (`movil`, `auriculares`, `papel`) y YOLO11-pose encuentra a la persona examinada (la más grande). Con eso se calculan `mirada` y `ausente`, y `src/boca.py` mide el movimiento de la boca para `hablar`. Las personas de fondo no se analizan.
2. `src/avisos.py` acumula rachas en **segundos reales**, así que funciona igual a 5 o a 30 FPS:
   - **Aviso:** dura al menos `min_segundos` (móvil _1,5_ s, auriculares y papel _2_ s, hablar _3_ s, mirada _4_ s, ausente _5_ s) con confianza ≥ _0,5_. Se marca en pantalla, se guarda una captura o un clip y una fila en `avisos.csv`.
   - **Dudoso** (resultado incierto): dura lo suficiente pero con confianza entre 0,25 y 0,5. Va en una lista aparte de menor prioridad y nunca se presenta como aviso.
   - Lo que no llega a la duración mínima se descarta (girar la cabeza un momento, toser).
3. Al terminar, `src/sesion.py` resume las incidencias por tipo, la primera vez que aparece cada una y el % de tiempo sin incidencias.
4. **El profesor decide.** El sistema no sanciona ni puntúa.

## 9. Riesgo según el RIA (Reglamento (UE) 2024/1689)

- **Clasificación: alto riesgo.** El Anexo III, punto 3.d, incluye los sistemas destinados a *vigilar y detectar comportamientos prohibidos de los estudiantes durante los exámenes*. Es exactamente nuestro caso de uso.
- **No es práctica prohibida** (art. 5): no hay identificación biométrica, ni categorización biométrica, ni reconocimiento de emociones. Se detectan **objetos y movimientos** (móvil, giro de cabeza, boca que se mueve), no estados emocionales. Nunca se interpreta «hablar» o «mirar» como nervios o intención.
- **Riesgos si se usara en un examen real:**
  - Acusaciones injustas por falsos avisos: calculadora vista como móvil, masticar visto como hablar.
  - Sesgo según la webcam, la luz, el tono de piel, las gafas o la mascarilla.
  - Alumnos con tics, discapacidades o que leen en voz baja, más señalados.
  - Sensación de vigilancia.
  - Grabación de terceros (familia, compañeros) que aparecen de fondo.
- **RGPD:** las imágenes son datos personales. Hacen falta una base legal (en el proyecto, el consentimiento), información, minimización y plazo de conservación.

| Medida | ¿Implementada en el proyecto? |
|---|---|
| Supervisión humana: el sistema solo señala y el profesor decide (art. 14) | Sí (diseño, app para el profesor) |
| Categoría «dudoso» separada y regla temporal para reducir acusaciones injustas | Sí (`src/avisos.py`) |
| Sin reconocimiento facial ni de emociones; sin audio | Sí (`src/detector.py`, `src/boca.py`) |
| Las personas de fondo no se analizan; consentimiento con opción de difuminar o borrar | Sí (`src/posturas.py`, `docs/consentimiento.pdf`) |
| Difuminado de caras en vídeo, capturas y clips | Sí (`--difuminar`, `src/privacidad.py`) |
| Registro de cada aviso y de cada detección (trazabilidad, art. 12) | Sí (`avisos.csv`, `detecciones.csv`) |
| Vídeos fuera del repositorio y borrado el 30/06/2027 | Sí (`.gitignore`) |
| Métricas por tipo y análisis de errores (exactitud, art. 15) | Sí (notebooks 03–05) |
| Evaluación de sesgos por persona, luz, gafas y webcam | Parcial (val y test con condiciones nuevas) |
| Sistema de gestión de riesgos, documentación técnica, evaluación de conformidad, registro en la base de datos de la UE, evaluación de impacto en derechos fundamentales y aviso a los alumnos | No (obligatorio antes de usarlo en exámenes reales) |

## 10. Limitaciones

- _p. ej. el giro mide la cabeza, no los ojos (mirar de reojo no se detecta); hablar se confunde con masticar o bostezar y no detecta susurrar; un auricular tapado por el pelo no se ve; un papel permitido (hoja de cálculo) también se detecta; s01 y s02 son la misma aula y el mismo día; incidencias «actuadas» más exageradas que las reales…_

## 11. Conclusiones y siguientes pasos

_…_ (p. ej. puntos faciales más precisos para la boca, aviso al alumno de que está siendo grabado, exportar a ONNX para ganar FPS en CPU, más personas y webcams en el dataset).
