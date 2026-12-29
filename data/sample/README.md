# Muestra para ver y ejecutar

En todo lo de esta carpeta aparece solo Ander, uno de los autores.

## Vídeo de ejemplo

- `ejemplo.mp4`: 113 s sin audio, montados con tres trozos de las grabaciones: giros de cabeza (0–40 s) y auriculares (40–68 s) de s01, y papel y móvil (68–113 s) de s02.
- `salida_esperada/`: el vídeo anotado, `avisos.csv`, `resumen.json` y `rendimiento.json` que produce este comando (unos 2 minutos en CPU), lanzado desde la carpeta del proyecto:

```bash
python -m src.procesar_video --video data/sample/ejemplo.mp4 --pesos weights/ft_propios_sinteticos.pt --stride 3 --salida outputs/ejemplo
```

Salen 9 avisos (3 de `mirada`, 1 de `auriculares`, 4 de `papel`, 1 de `movil`) y 1 dudoso. El dudoso es un falso `papel` entre 34 y 38 s: ahí no hay ninguna hoja.

**No es una prueba del modelo.** s02 se usó para entrenar y s01 para validar; el vídeo solo enseña cómo funciona.

## Fotogramas

`fotogramas/`: 357 imágenes de 1280 × 720 (160 de s01, 117 de s02 y 80 de s03), cada una con su `.txt` en formato YOLO. Clases: `0` movil, `1` auriculares, `2` papel. Un `.txt` vacío es una imagen sin objetos etiquetados. En s01 no se etiquetó `papel`.

| Sesión | movil | auriculares | papel |
|---|---|---|---|
| s01 | 1 | 126 | 0 |
| s02 | 13 | 14 | 33 |
| s03 | 78 | 0 | 10 |

Son una parte de los 2264 fotogramas del proyecto: aquellos en los que no aparece ningún compañero ni se lee una hoja con datos. El resto y las grabaciones completas no se publican.
