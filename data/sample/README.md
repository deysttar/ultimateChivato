# Muestra de ejemplo

- `ejemplo.mp4`: 20–40 s de una sesión de quien autorizó la muestra (cara difuminada si así lo pidió):
  estudiar, coger el móvil, dejarlo en la mesa, levantarse.
- `salida_esperada/`: `avisos.csv`, `resumen.json` y `rendimiento.json` que produce
  `python -m src.procesar_video --video data/sample/ejemplo.mp4 --pesos weights/best.pt --salida data/sample/salida_esperada`
- `fotogramas/`: 10–20 fotogramas etiquetados (imagen + `.txt` YOLO) como muestra del dataset.
