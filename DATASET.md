# Ficha del dataset · Examen por webcam

> Rellenar con los números que imprime el notebook 02 (`docs/recuento_por_particion.csv`).

## 1. Propósito

Detectar **móviles, auriculares y papel** en imágenes de la webcam de un portátil durante un examen. `mirada`, `ausente` y `hablar` **no se etiquetan**: salen de YOLO-pose y del movimiento de la boca.

## 2. Clases

| id | Clase | Definición |
|---|---|---|
| 0 | `movil` | Teléfono móvil visible: en la mano, junto a la cara, bajo la mesa, en la mesa o parcialmente tapado |
| 1 | `auriculares` | Auriculares de botón o de diadema, puestos o en la mano, y el estuche de los de botón |
| 2 | `papel` | Hoja, nota, pósit o chuleta visible: en la mano, levantada delante de la cámara o sobre la mesa |

## 3. Procedencia

### Sesiones propias (train, val y test)

| Campo | Valor |
|---|---|
| Quién graba | Ander y Byron, con voluntarios. Quien sale de fondo firma `docs/consentimiento.pdf` |
| Cómo | Webcam del portátil (1280×720, ~30 fps, sin audio); `python -m src.webcam --solo-grabar` |
| Guion | `notebooks/01`: examen normal con incidencias cortas y repetidas + negativos difíciles |
| Fotogramas | 1–2 por segundo, sin casi-duplicados (`src/datos.py`) |
| Ficha de cada sesión | `data/sesiones.csv` |

| Sesión | Fecha | Sitio | Duración | Fotogramas | Con otra persona de fondo | Partición |
|---|---|---|---|---|---|---|
| s01 | 09/12/2026 | aula, luz fluorescente | 14 min | 328 | 100 | train |
| s02 | 09/12/2026 | aula, luz fluorescente | 36 min | 638 | 282 | train |

### Datos sintéticos (solo train)

No se usan datasets públicos (decisión del 14/12/2026). Para dar variedad sin volver a etiquetar, el notebook 02 genera imágenes `syn_` a partir de las de **train** ya etiquetadas (`src/sintetico.py`):

- **Copiar y pegar objetos:** los `movil`, `auriculares` y `papel` etiquetados se recortan y se pegan en otros fotogramas de train, en la mitad baja (manos y mesa), a otro tamaño, volteados a veces y con el brillo ajustado al fondo. Las clases con menos ejemplos se eligen más.
- **Otros colores:** los móviles (carcasa de color, negro, blanco) y los auriculares (de color, negros) cambian de color para simular otros modelos. La mano y la oreja no se tocan.
- **Geometría** (las cajas se recalculan): espejo, rotación de ±15°, zoom, alejar y combinaciones; los objetos pegados pueden ir inclinados ±40°. Sin imágenes boca abajo: una webcam no ve así.
- **Luz:** normal, poca, mucha, contraluz, tono cálido o frío, contraste alto o bajo.
- **Calidad de webcam:** normal, baja resolución y JPEG, movimiento, ruido, desenfoque.
- Cada imagen lleva una geometría, una luz y una calidad, repartidas a partes iguales. Se generan en el portátil con `python -m src.sinteticos_local` (→ `sinteticos_syn.zip`).

| Imágenes sintéticas | Recortes de origen por clase | Objetos pegados por clase |
|---|---|---|
| _N_ | _movil N · auriculares N · papel N_ | _…_ |

**Límites:** son la misma persona, aula y día que el origen; los objetos pegados repiten los mismos recortes. No sustituyen a grabar sesiones nuevas. Su efecto se mide en validación (`ft_propios` frente a `ft_propios_sinteticos`).

## 4. Reglas de etiquetado

1. Se etiqueta **todo objeto visible** de las tres clases, con la caja ajustada a la parte que se ve.
2. Si el objeto está prohibido o no lo decide el sistema, no quien etiqueta. Un papel o un móvil sobre la mesa **también** se marca.
3. Calculadoras, gomas, bolígrafos, botellas, mandos y la mano en la cara o la oreja **no** se etiquetan: son negativos difíciles.
4. Si un humano no lo distingue ni mirando el vídeo, no se etiqueta. Casos así: _N_.
5. Revisión cruzada: cada uno revisa al menos el 10 % de las imágenes de otro. Correcciones: _N_.
6. Pre-etiquetado del móvil con YOLO11n COCO (`cell phone`) y corrección manual: _sí / no_.

## 5. Particiones (por sesión)

| Partición | Sesiones propias | Otros | Imágenes | Negativos (%) | `movil` | `auriculares` | `papel` |
|---|---|---|---|---|---|---|---|
| train | s01–s05 | sintéticos `syn_` | | | | | |
| val | s06 | — | | | | | |
| test | s07–s08 | — | | | | | |

**Por qué por sesión:** los fotogramas de un mismo vídeo son casi iguales. Repartirlos al azar pondría «la misma foto» en train y en test, y las métricas saldrían infladas. El notebook 02 lo comprueba (`comprobar_fuga`, `publicos_fuera_de_train`, que también vigila los `syn_`).

**Generalización:** s01 y s02 son la misma aula y el mismo día, así que van a train. Val y test tienen que incluir a otra persona, otro sitio u otra luz (`data/sesiones.csv`).

## 6. Casos difíciles y negativos

| Caso | Nº imágenes | Partición |
|---|---|---|
| Móvil tapado por la mano o bajo la mesa | | |
| Auricular de botón tapado por el pelo | | |
| Papel delante de la cara o a contraluz | | |
| Objetos parecidos (calculadora, estuche, botella) | | |
| Sin ningún objeto (negativos) | | |

## 7. Eventos anotados (para medir el caso de uso)

`data/eventos_val.csv` y `data/eventos_test.csv`, una fila por incidencia real: `video, tipo, inicio_s, fin_s, notas`, con tipo en `movil, auriculares, papel, mirada, ausente, hablar`. Los anota quien grabó, con el guion y revisando el vídeo.

## 8. Privacidad y conservación

Vídeos y fotogramas solo en el equipo, en Drive privado y en Roboflow privado. En el repositorio solo hay una muestra (`data/sample/`) en la que aparece únicamente Ander. Las personas de fondo eligen en el consentimiento: usar, difuminar o borrar sus fotogramas. Borrado de todo el 30/06/2027.
