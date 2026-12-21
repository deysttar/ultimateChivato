# Examen por webcam

**Ander · Byron** — Sistemas de Aprendizaje Automático, Ud. 5 (proyecto core YOLO) — CEBANC, curso 2026–2027

La webcam del portátil del alumno graba el examen. El sistema **señala** incidencias para que el profesor las revise:

| Incidencia | Cómo se detecta |
|---|---|
| 📱 `movil` | YOLO11 ajustado con nuestras grabaciones (COCO ya trae `cell phone`: es la referencia) |
| 🎧 `auriculares` | YOLO11 ajustado (de botón, estuche o diadema) |
| 📄 `papel` | YOLO11 ajustado (hoja, nota, pósit, chuleta) |
| 👀 `mirada` | YOLO11-pose: cabeza girada (la nariz se desplaza respecto a los ojos) |
| 🚶 `ausente` | YOLO11-pose: no hay nadie delante de la cámara |
| 🗣 `hablar` | Movimiento de la boca, **sin audio**: la zona de la boca cambia mucho más que la frente durante ≥ 1 s |

Una detección suelta no es una incidencia: tiene que durar un tiempo mínimo (regla temporal, `configs/avisos.yaml`). Las que tienen confianza intermedia salen como **dudosas**, aparte.

El sistema **no decide nada**: genera una lista de incidencias con su clip y el profesor decide. No reconoce a nadie ni analiza emociones. Según el RIA es un sistema de **alto riesgo** (Anexo III, punto 3; ver [`docs/INFORME.md`](docs/INFORME.md) §9).

## Instalar la web en otro ordenador (Windows)

Necesita Python 3.10–3.13 ([python.org](https://www.python.org/downloads/), marcar *Add to PATH*) y Git.

```powershell
git clone https://github.com/deysttar/ultimateChivato.git examen-webcam
cd examen-webcam
.\instalar.bat     # una vez: crea .venv e instala lo necesario (~5 min, baja PyTorch)
.\iniciar.bat      # arranca y abre http://localhost:8600 (usar Chrome)
```

En Linux/macOS: `./instalar.sh` y `./iniciar.sh`. Los modelos ya vienen en `weights/` (`best.pt`, `ft_propios_sinteticos.pt`, `yolo11n.pt`, `yolo11n-pose.pt`); se eligen en el selector **Modelo** de la web. Para añadir otro, copiar su `.pt` a `weights/`.

## Uso rápido

```bash
pip install -r requirements.txt

python -m src.webcam                         # en directo con la webcam (q = salir, p = pausa)
python -m src.webcam --pesos yolo11n.pt      # referencia COCO sin entrenar (solo móvil)
streamlit run app/app.py                     # demo web: subir el vídeo de un examen y revisar las incidencias
python -m web.servidor                       # supervisión en directo con webcam: http://localhost:8600 (Chrome)
python -m src.procesar_video --video data/sample/ejemplo.mp4 --pesos weights/best.pt --salida outputs/ejemplo --difuminar
```

Salida (`outputs/sesion_<fecha>/` o `--salida`): `avisos.csv` (cada incidencia con inicio, duración y confianza), `resumen.json` (incidencias por tipo, % de tiempo sin incidencias, dudosas), `rendimiento.json` (FPS y latencia), `capturas/` o `clips/` y el vídeo anotado.

## Orden de trabajo

| Paso | Dónde | Qué |
|---|---|---|
| 0 | `notebooks/00_hello_world.ipynb` (Colab) | Hello World YOLO: umbrales 0,25 frente a 0,50, CSV/JSON, fallos |
| 1 | Portátil: `python -m src.webcam --solo-grabar --salida data/raw_videos/s03_byron_casa.mp4` | Grabar exámenes simulados con el guion del notebook 01 |
| 2 | `notebooks/01_grabacion_examen.ipynb` | Extraer fotogramas → Roboflow (`movil`, `auriculares`, `papel`) |
| 3 | `notebooks/02_dataset_propio_y_publicos.ipynb` | Lee los zips de Roboflow de Drive, reparte **por sesión** y genera datos sintéticos **solo en train** |
| 4 | `notebooks/03_entrenamiento_validacion.ipynb` | Referencia COCO frente a ajustes; elección por mAP50 y FPS en CPU; umbral; regla temporal; hablar; MLflow |
| 5 | `notebooks/05_pose_y_boca.ipynb` | Ajuste de mirada, ausente y hablar (validación) |
| 6 | `notebooks/04_evaluacion_test.ipynb` | Test una sola vez: P/R/AP por clase, errores, incidencias reales |
| 7 | Portátil: `python -m src.webcam` | FPS reales en directo → `rendimiento.json` (lo lee el notebook 04) |

**En Colab:** el código va en `Mi unidad/YOLO-PROYECTO/examen-webcam/` y los zips exportados de Roboflow (uno por sesión, formato COCO o YOLOv11) en `Mi unidad/YOLO-PROYECTO/datasets/`. Si la carpeta la comparte otra persona, añadidla con *Añadir acceso directo a Mi unidad*. Cada notebook monta Drive e instala `requirements.txt`. Para entrenar: *Entorno de ejecución → GPU T4*. La webcam en directo se ejecuta **en el portátil**.

### Sesiones grabadas

| Sesión | Vídeo | Fotogramas | Partición |
|---|---|---|---|
| s01 | `s01_ander_aula.mp4` (14 min) | 328 | train |
| s02 | `s02_aula.mp4` (36 min) | 638 | train |

Partición **provisional** (`configs/particiones.yaml`): s02 en train y s01 en validación, sin test. Faltan sesiones con otra persona, sitio o luz para la validación (s06) y el test (s07–s08) definitivos.

## Estructura

```
src/
  detector.py        YOLO / RT-DETR / YOLO-pose con la misma interfaz; giro de cabeza; móvil en la mano
  posturas.py        incidencias del fotograma: objetos + ausente + mirada + hablar
  boca.py            hablar sin audio: movimiento de la boca frente a la frente
  avisos.py          regla temporal: rachas → aviso / dudoso / descartado
  analizador.py      núcleo común: fotograma → detecciones → avisos → fotograma anotado
  webcam.py          directo con la webcam (y --solo-grabar para crear el dataset)
  procesar_video.py  mismo análisis sobre un vídeo grabado (evaluación y demo)
  sesion.py          resumen del examen: incidencias por tipo, % sin incidencias
  salidas.py         CSV, JSON, vídeo H.264, clips
  metricas.py        P, R, AP50 por clase y métricas de eventos (recall, falsos / 10 min)
  datos.py           fotogramas, zips COCO de Roboflow, reparto por sesión
  sintetico.py       datos sintéticos: objetos pegados y otras condiciones de cámara
  preparar.py        dataset completo desde los zips de Drive en un paso (lo usan 03 y 04 si falta)
  privacidad.py      difuminado de caras (pose o Haar)
app/app.py           demo Streamlit para el profesor
web/                 supervisión en directo: servidor.py (FastAPI) + static/ (interfaz) · riesgo en src/riesgo.py · elige entre los .pt de weights/
configs/             avisos, particiones, experimentos, datasets públicos, data.yaml
data/                sesiones.csv, eventos_val.csv, eventos_test.csv, muestra (los vídeos NO se suben)
docs/                INFORME.md, consentimiento.pdf, plan.pdf, figuras y tablas de los notebooks
```

## Correspondencia con la rúbrica

| Criterio | Evidencia |
|---|---|
| Hello World | `notebooks/00` → `outputs/hello_world/` (imágenes, CSV, JSON, comparación de umbrales) |
| Problema y tipo de solución | `docs/INFORME.md` §1–2 |
| Recogida y etiquetado | `notebooks/01–02`, `DATASET.md`, `data/sesiones.csv`, reglas de etiquetado, revisión cruzada |
| Particiones sin fuga | `configs/particiones.yaml`, `comprobar_fuga()` y `publicos_fuera_de_train()` (notebook 02) |
| Referencia frente a mejora (validación) | `notebooks/03` → `docs/comparacion_validacion.*`, MLflow |
| Prueba reservada y errores | `notebooks/04` → `docs/resultados_test.csv`, `docs/errores/`, `docs/eventos_test_resultado.csv` |
| Integración (resultado incierto) | `src/avisos.py`: aviso / **dudoso** / descartado; el profesor decide |
| Demo y stack | `src/webcam.py`, `app/app.py`, `rendimiento.json`; pruebas de la regla temporal y de hablar (notebooks 03–05) |
| Riesgo RIA | `docs/INFORME.md` §9, `docs/consentimiento.pdf` |

## Privacidad

- Los vídeos y fotogramas **no se suben** al repositorio (`.gitignore`). Roboflow en proyecto **privado**.
- Quien aparezca de fondo firma `docs/consentimiento.pdf` (opciones: usar, difuminar o borrar sus fotogramas). La lista de fotogramas con otras personas está en `data/frames/revisar_otras_personas.csv`. Borrado de todo el **30/06/2027**.
- `--difuminar` pixela las caras en el vídeo anotado, las capturas y los clips.
- La clave de Roboflow nunca se escribe en el código: variable `ROBOFLOW_API_KEY` o `getpass`.
