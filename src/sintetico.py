"""Datos sintéticos a partir de los fotogramas YA etiquetados (no hay que volver a etiquetar).

Dos técnicas, combinables en la misma imagen:

1. **Copiar y pegar objetos**: se recortan los `movil`, `auriculares` y `papel` etiquetados y
   se pegan en otro fotograma (otra posición, otro tamaño, ajustados a la luz del fondo).
   La caja nueva es donde se pega: la etiqueta sale sola. Se eligen más a menudo las
   clases con menos ejemplos.
2. **Geometría** (las cajas se recalculan): espejo, rotación de ±15°, zoom (más cerca),
   alejar (más lejos) y combinaciones. Los objetos pegados además pueden ir inclinados ±40°.
3. **Luz**: normal, poca, mucha, contraluz, tono cálido o frío, contraste alto o bajo.
4. **Calidad de webcam**: normal, baja resolución + JPEG, movimiento, ruido, desenfoque.

Cada imagen lleva una geometría, una luz y una calidad, repartidas a partes iguales entre
todas las imágenes, para que haya "de todo un poco".

Reglas para que no haya fuga:
- Solo se usan imágenes de **train** como origen (nunca val ni test).
- Las imágenes salen con prefijo `syn_` y se guardan **solo en train**.
"""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PREFIJO = "syn"


# ----------------------------------------------------------------------------- etiquetas
def leer_cajas(txt: Path, w: int, h: int) -> list[tuple[int, int, int, int, int]]:
    """[(clase, x1, y1, x2, y2)] en píxeles a partir de un .txt YOLO."""
    cajas = []
    if txt.exists():
        for linea in txt.read_text().splitlines():
            p = linea.split()
            if len(p) != 5:
                continue
            c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
            x1, y1 = int(round((cx - bw / 2) * w)), int(round((cy - bh / 2) * h))
            x2, y2 = int(round((cx + bw / 2) * w)), int(round((cy + bh / 2) * h))
            cajas.append((c, max(0, x1), max(0, y1), min(w, x2), min(h, y2)))
    return cajas


def escribir_cajas(txt: Path, cajas, w: int, h: int) -> None:
    lineas = [f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
              for c, x1, y1, x2, y2 in cajas if x2 - x1 >= 2 and y2 - y1 >= 2]
    txt.write_text("\n".join(lineas))


def _solapa(a, b, maximo: float = 0.15) -> bool:
    """True si a y b se tapan: la intersección supera `maximo` del área de la MENOR
    (así tampoco se pega un objeto encima de otro pequeño ya etiquetado)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    menor = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return menor > 0 and ix * iy / menor > maximo


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


# ----------------------------------------------------------------------------- recortes
def banco_de_recortes(imagenes: list[Path], margen: float = 0.08, lado_min: int = 12) -> list[dict]:
    """Recorta cada objeto etiquetado (con un pequeño margen para fundir los bordes)."""
    banco = []
    for img in imagenes:
        txt = img.parent.parent / "labels" / (img.stem + ".txt")
        if not txt.exists() or not txt.read_text().strip():
            continue
        im = cv2.imread(str(img))
        if im is None:
            continue
        h, w = im.shape[:2]
        for c, x1, y1, x2, y2 in leer_cajas(txt, w, h):
            bw, bh = x2 - x1, y2 - y1
            if bw < lado_min or bh < lado_min:
                continue
            mx, my = int(bw * margen), int(bh * margen)
            X1, Y1, X2, Y2 = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
            banco.append({"clase": c, "recorte": im[Y1:Y2, X1:X2].copy(),
                          "caja": (x1 - X1, y1 - Y1, x2 - X1, y2 - Y1), "origen": img.name})
    return banco


def _mascara_suave(h: int, w: int, borde: int) -> np.ndarray:
    m = np.zeros((h, w), np.float32)
    b = max(1, min(borde, h // 3, w // 3))
    m[b:h - b, b:w - b] = 1.0
    k = 2 * b + 1
    return cv2.GaussianBlur(m, (k, k), 0)[..., None]


def _rotar_recorte(rec: np.ndarray, mascara: np.ndarray, caja, ang: float):
    """Gira el recorte (y su máscara) `ang` grados ampliando el lienzo. La caja nueva es la
    que encierra las 4 esquinas giradas de la caja del objeto."""
    h, w = rec.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 1, int(h * cos + w * sin) + 1
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    rec2 = cv2.warpAffine(rec, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    m2 = cv2.warpAffine(mascara, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    x1, y1, x2, y2 = caja
    esq = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], np.float32) @ M.T
    caja2 = (int(esq[:, 0].min()), int(esq[:, 1].min()), int(esq[:, 0].max()), int(esq[:, 1].max()))
    return rec2, (m2[..., None] if m2.ndim == 2 else m2), caja2


def pegar(fondo: np.ndarray, obj: dict, ocupadas: list, rng: random.Random,
          escala: tuple[float, float] = (0.6, 1.15), zona_y: float = 0.4, intentos: int = 30,
          prob_color: float = 0.0, objeto: str = "movil", prob_giro: float = 0.6, giro_max: float = 40):
    """Pega un recorte en un sitio libre. Devuelve la caja nueva (clase, x1, y1, x2, y2) o None.

    zona_y: el objeto se pega por debajo de esta altura relativa (manos y mesa, no la cara
    ni la pared del fondo)."""
    H, W = fondo.shape[:2]
    rec = obj["recorte"]
    s = rng.uniform(*escala)
    s = min(s, 0.3 * W / rec.shape[1], 0.4 * H / rec.shape[0])      # que no ocupe media imagen
    rw, rh = max(4, int(rec.shape[1] * s)), max(4, int(rec.shape[0] * s))
    rec = cv2.resize(rec, (rw, rh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if rng.random() < 0.5:                                                # volteo horizontal
        rec = rec[:, ::-1]
        cx1, cy1, cx2, cy2 = obj["caja"]
        caja = (obj["recorte"].shape[1] - cx2, cy1, obj["recorte"].shape[1] - cx1, cy2)
    else:
        caja = obj["caja"]
    caja = tuple(int(v * s) for v in caja)
    if prob_color and rng.random() < prob_color:
        rec = np.ascontiguousarray(rec)
        recolorear(rec, caja, rng, objeto)
    m = _mascara_suave(rh, rw, max(2, int(0.08 * min(rw, rh))))
    if rng.random() < prob_giro:                                          # objeto inclinado
        rec, m, caja = _rotar_recorte(np.ascontiguousarray(rec), m[..., 0], caja, rng.uniform(-giro_max, giro_max))
        rh, rw = rec.shape[:2]
        if rw >= W or rh >= H:
            return None
    for _ in range(intentos):
        x, y = rng.randint(0, W - rw), rng.randint(min(int(zona_y * H), H - rh), H - rh)
        nueva = (x + caja[0], y + caja[1], x + caja[2], y + caja[3])
        # el recorte entero (no solo la caja) no puede tapar ningún objeto ya etiquetado
        if not any(_solapa((x, y, x + rw, y + rh), o[1:], 0.05) or _solapa(nueva, o[1:]) for o in ocupadas):
            break
    else:
        return None
    zona = fondo[y:y + rh, x:x + rw].astype(np.float32)
    r = rec.astype(np.float32)
    # igualar el brillo del objeto al del sitio donde se pega (sin pasarse)
    f = np.clip((0.5 + 0.5 * zona.mean() / max(r.mean(), 1.0)), 0.7, 1.3)
    r = np.clip(r * f, 0, 255)
    fondo[y:y + rh, x:x + rw] = (m * r + (1 - m) * zona).astype(np.uint8)
    return (obj["clase"], *nueva)


# ----------------------------------------------------------------------------- color del móvil
def _mascara_piel(im: np.ndarray) -> np.ndarray:
    """1 donde parece piel (la mano que sujeta el móvil no se recolorea)."""
    ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
    piel = cv2.inRange(ycc, (0, 133, 77), (255, 173, 127))
    piel = cv2.dilate(piel, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(piel, (7, 7), 0).astype(np.float32) / 255.0


def _mascara_objeto(zona: np.ndarray) -> np.ndarray:
    """Separa el objeto del fondo que queda dentro de la caja (GrabCut con la caja como
    pista). Si falla, devuelve toda la caja."""
    h, w = zona.shape[:2]
    if h < 12 or w < 12:
        return np.ones((h, w), np.float32)
    try:
        m = np.zeros((h, w), np.uint8)
        b = max(2, int(0.03 * min(h, w)))
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(zona, m, (b, b, w - 2 * b, h - 2 * b), bg, fg, 3, cv2.GC_INIT_WITH_RECT)
        obj = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
        if obj.mean() < 0.25:            # no ha encontrado bien el objeto: mejor toda la caja
            return np.ones((h, w), np.float32)
        return cv2.GaussianBlur(obj, (5, 5), 0)
    except cv2.error:
        return np.ones((h, w), np.float32)


def _recolorear_blanco(im, caja, zona, hsv, rng) -> str:
    """Auriculares (plástico blanco): se pinta solo lo blanco / gris claro, que se separa
    bien de la piel y del pelo (estos tienen más color)."""
    x1, y1, x2, y2 = caja
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mascara = ((v > 120) & (sat < 80)).astype(np.uint8)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if mascara.sum() < 6:
        return "ninguno"
    if rng.random() < 0.7:
        tipo = "color"
        h[:] = rng.uniform(0, 180)
        sat[:] = rng.uniform(110, 210)
        v[:] = v * rng.uniform(0.6, 0.85)
    else:
        tipo = "negro"
        sat[:] *= 0.2
        v[:] = v * rng.uniform(0.18, 0.3)
    nueva = cv2.cvtColor(np.clip(hsv, 0, [179, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2BGR)
    peso = cv2.GaussianBlur(mascara.astype(np.float32), (3, 3), 0)[..., None]
    im[y1:y2, x1:x2] = (peso * nueva + (1 - peso) * zona).astype(np.uint8)
    return tipo


def recolorear(im: np.ndarray, caja: tuple[int, int, int, int], rng: random.Random,
               objeto: str = "movil") -> str:
    """Cambia el color del objeto dentro de `caja` (en el sitio) para simular OTRO objeto:
    - movil: carcasa de color (rojo, azul, verde, rosa...), negro o blanco / plateado.
    - auriculares: de color o negros (los originales ya son blancos).
    No toca la piel (mano, oreja). En el móvil tampoco toca los brillos de la pantalla.
    Devuelve el tipo aplicado."""
    x1, y1, x2, y2 = caja
    if x2 - x1 < 4 or y2 - y1 < 4:
        return "ninguno"
    zona = im[y1:y2, x1:x2]
    hsv = cv2.cvtColor(zona, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if objeto == "auriculares":
        return _recolorear_blanco(im, (x1, y1, x2, y2), zona, hsv, rng)
    p_color, p_negro = (0.65, 0.5) if objeto == "movil" else (0.7, 1.0)   # auriculares: color o negro
    if rng.random() < p_color:                                # carcasa de color
        tipo = "color"
        h[:] = rng.uniform(0, 180)
        sat[:] = np.maximum(sat, rng.uniform(70, 190))
        v[:] = np.clip(v * rng.uniform(0.85, 1.15), 0, 255)
    elif rng.random() < p_negro:                              # negro
        tipo = "negro"
        sat[:] *= 0.3
        v[:] *= rng.uniform(0.35, 0.6)
    else:                                                     # móvil blanco / plateado
        tipo = "blanco"
        sat[:] *= 0.2
        v[:] = np.clip(v * rng.uniform(1.3, 1.7) + 20, 0, 255)
    nueva = cv2.cvtColor(np.clip(hsv, 0, [179, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2BGR)
    peso = (1.0 - _mascara_piel(zona)) * _mascara_objeto(zona)
    if objeto == "movil":                                     # pantalla encendida
        peso *= (cv2.cvtColor(zona, cv2.COLOR_BGR2GRAY) < 235).astype(np.float32)
    peso = cv2.GaussianBlur(peso, (5, 5), 0)[..., None]
    im[y1:y2, x1:x2] = (peso * nueva + (1 - peso) * zona).astype(np.uint8)
    return tipo


# ----------------------------------------------------------------------------- cámara
def _poca_luz(im, rng):
    g = rng.uniform(1.6, 2.3)
    im = (255 * (im / 255.0) ** g).astype(np.uint8)
    return _ruido(im, rng, 6, 12)


def _contraluz(im, rng):
    h, w = im.shape[:2]
    lado = np.linspace(0, 1, w, dtype=np.float32)
    if rng.random() < 0.5:
        lado = lado[::-1]
    grad = (lado ** 2)[None, :, None] * rng.uniform(90, 160)
    oscurece = rng.uniform(0.6, 0.85)                       # la cara queda más oscura
    return np.clip(im.astype(np.float32) * oscurece + grad, 0, 255).astype(np.uint8)


def _temperatura(im, rng):
    t = rng.uniform(0.12, 0.25) * (1 if rng.random() < 0.5 else -1)   # + cálido / - frío
    f = np.array([1 - t, 1.0, 1 + t], np.float32)                     # BGR
    return np.clip(im.astype(np.float32) * f, 0, 255).astype(np.uint8)


def _webcam_mala(im, rng):
    h, w = im.shape[:2]
    s = rng.uniform(0.3, 0.5)
    im = cv2.resize(cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), (w, h))
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(15, 35)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _movimiento(im, rng):
    k = rng.choice([7, 9, 11, 13])
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    ang = rng.uniform(-30, 30)
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), ang, 1.0)
    ker = cv2.warpAffine(ker, M, (k, k))
    return cv2.filter2D(im, -1, ker / max(ker.sum(), 1e-6))


def _ruido(im, rng, a=8, b=18):
    sigma = rng.uniform(a, b)
    n = np.random.default_rng(rng.randint(0, 2**31)).normal(0, sigma, im.shape).astype(np.float32)
    return np.clip(im.astype(np.float32) + n, 0, 255).astype(np.uint8)


def _mucha_luz(im, rng):
    """Sobreexpuesta: ventana, flexo fuerte o la webcam ajustando mal."""
    g = rng.uniform(0.45, 0.7)
    im = (255 * (im / 255.0) ** g).astype(np.float32) + rng.uniform(5, 30)
    return np.clip(im, 0, 255).astype(np.uint8)


def _contraste(im, rng):
    """Contraste bajo (imagen lavada) o alto (sombras duras)."""
    c = rng.uniform(0.55, 0.75) if rng.random() < 0.5 else rng.uniform(1.3, 1.6)
    media = im.mean()
    return np.clip((im.astype(np.float32) - media) * c + media, 0, 255).astype(np.uint8)


def _desenfoque(im, rng):
    """Webcam desenfocada."""
    k = rng.choice([3, 5, 7])
    return cv2.GaussianBlur(im, (k, k), 0)


def _ninguna(im, rng):
    return im


# Cada imagen sintética recibe UNA luz y UNA calidad (repartidas a partes iguales)
LUCES = {"normal": _ninguna, "poca_luz": _poca_luz, "mucha_luz": _mucha_luz, "contraluz": _contraluz,
         "temperatura": _temperatura, "contraste": _contraste}
CALIDADES = {"normal": _ninguna, "webcam_mala": _webcam_mala, "movimiento": _movimiento, "ruido": _ruido,
             "desenfoque": _desenfoque}
CONDICIONES = {**{k: v for k, v in LUCES.items() if k != "normal"},
               **{k: v for k, v in CALIDADES.items() if k != "normal"}}


# ----------------------------------------------------------------------------- geometría
def _transformar_cajas(cajas, M, w, h, visible_min: float = 0.4):
    """Aplica la matriz afín M (2x3) a las cajas. Quita las que quedan casi fuera."""
    nuevas = []
    for c, x1, y1, x2, y2 in cajas:
        esq = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], np.float32) @ M.T
        a1, b1, a2, b2 = esq[:, 0].min(), esq[:, 1].min(), esq[:, 0].max(), esq[:, 1].max()
        area = max(1.0, (a2 - a1) * (b2 - b1))
        c1, d1, c2, d2 = max(0, a1), max(0, b1), min(w, a2), min(h, b2)
        if c2 <= c1 or d2 <= d1 or (c2 - c1) * (d2 - d1) / area < visible_min:
            continue
        nuevas.append((c, int(c1), int(d1), int(c2), int(d2)))
    return nuevas


def _warp_con_fondo(im, M, flags=cv2.INTER_LINEAR):
    """Aplica M y rellena lo que queda fuera con la propia imagen muy desenfocada (sin
    rayas ni bordes negros, y sin copias de objetos sin etiqueta)."""
    h, w = im.shape[:2]
    out = cv2.warpAffine(im, M, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    dentro = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    fondo = cv2.GaussianBlur(cv2.resize(im, (w // 8, h // 8), interpolation=cv2.INTER_AREA), (0, 0), 6)
    fondo = cv2.resize(fondo, (w, h), interpolation=cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(dentro, (9, 9), 0).astype(np.float32)[..., None] / 255.0
    return (a * out + (1 - a) * fondo).astype(np.uint8)


def _geo_espejo(im, cajas, rng):
    """Imagen en espejo (muchas webcams muestran la imagen invertida)."""
    h, w = im.shape[:2]
    return im[:, ::-1].copy(), [(c, w - x2, y1, w - x1, y2) for c, x1, y1, x2, y2 in cajas]


def _geo_rotacion(im, cajas, rng):
    """Webcam torcida o cabeza inclinada: giro de ±15° con un poco de zoom para no ver bordes."""
    h, w = im.shape[:2]
    ang = rng.uniform(4, 15) * (1 if rng.random() < 0.5 else -1)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0 + abs(ang) / 60)
    return _warp_con_fondo(im, M), _transformar_cajas(cajas, M, w, h)


def _geo_zoom(im, cajas, rng):
    """Más cerca de la webcam: zoom 1,15–1,5 sobre una zona al azar."""
    h, w = im.shape[:2]
    z = rng.uniform(1.15, 1.5)
    tx, ty = rng.uniform(0, w * (z - 1)), rng.uniform(0, h * (z - 1))
    M = np.array([[z, 0, -tx], [0, z, -ty]], np.float32)
    im2 = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return im2, _transformar_cajas(cajas, M, w, h)


def _geo_alejar(im, cajas, rng):
    """Más lejos de la webcam: la imagen se reduce (0,7–0,9) y se rellena el borde."""
    h, w = im.shape[:2]
    z = rng.uniform(0.7, 0.9)
    tx, ty = rng.uniform(0, w * (1 - z)), rng.uniform(0, h * (1 - z))
    M = np.array([[z, 0, tx], [0, z, ty]], np.float32)
    im2 = _warp_con_fondo(im, M, cv2.INTER_AREA)
    return im2, _transformar_cajas(cajas, M, w, h)


def _componer(*fs):
    def g(im, cajas, rng):
        for f in fs:
            im, cajas = f(im, cajas, rng)
        return im, cajas
    return g


GEOMETRIAS = {"normal": lambda im, cajas, rng: (im, cajas), "espejo": _geo_espejo, "rotacion": _geo_rotacion,
              "zoom": _geo_zoom, "alejar": _geo_alejar, "espejo+rotacion": _componer(_geo_espejo, _geo_rotacion),
              "rotacion+zoom": _componer(_geo_rotacion, _geo_zoom)}


def _reparto(opciones: list[str], n: int, rng: random.Random) -> list[str]:
    """Lista de n elementos con todas las opciones repetidas por igual, en orden aleatorio."""
    lista = (opciones * (n // len(opciones) + 1))[:n]
    rng.shuffle(lista)
    return lista


# ----------------------------------------------------------------------------- generación
def generar_sinteticos(dataset: str | Path, nombres: dict[int, str], n: int = 400, prob_pegar: float = 0.7,
                       max_objetos: int = 2, semilla: int = 42, prob_color: float = 0.7,
                       clases_color: tuple[str, ...] = ("movil", "auriculares"), peso_clase: dict[str, float] | None = None) -> dict:
    """Crea `n` imágenes `syn_<origen>_<k>.jpg` en dataset/train a partir de train.

    Borra antes los `syn_` anteriores (se puede repetir sin acumular).
    """
    rng = random.Random(semilla)
    train = Path(dataset) / "train"
    di, dl = train / "images", train / "labels"
    for p in list(di.glob(f"{PREFIJO}_*")) + list(dl.glob(f"{PREFIJO}_*")):
        p.unlink()
    origenes = sorted(p for p in di.glob("*") if not p.name.startswith(("pub", PREFIJO)))
    if not origenes:
        raise FileNotFoundError(f"No hay imágenes propias en {di}")
    banco = banco_de_recortes(origenes)
    por_clase = Counter(o["clase"] for o in banco)
    # más probabilidad para las clases con menos ejemplos (1/n)
    peso_clase = peso_clase or {}
    pesos = [peso_clase.get(nombres.get(o["clase"]), 1.0) / por_clase[o["clase"]] for o in banco]
    ids_color = {k for k, v in nombres.items() if v in clases_color}
    colores = Counter()

    pegadas, condiciones, sin_hueco = Counter(), Counter(), 0
    geos = _reparto(list(GEOMETRIAS), n, rng)
    luces = _reparto(list(LUCES), n, rng)
    calidades = _reparto(list(CALIDADES), n, rng)
    for k in range(n):
        org = rng.choice(origenes)
        im = cv2.imread(str(org))
        h, w = im.shape[:2]
        cajas = leer_cajas(dl / (org.stem + ".txt"), w, h)
        # el móvil que ya sale en la foto pasa a ser "otro móvil" (otro color)
        for c, x1, y1, x2, y2 in cajas:
            if c in ids_color and rng.random() < prob_color:
                colores[f"{nombres[c]}_{recolorear(im, (x1, y1, x2, y2), rng, nombres[c])}"] += 1
        if banco and rng.random() < prob_pegar:
            for _ in range(rng.randint(1, max_objetos)):
                obj = rng.choices(banco, weights=pesos, k=1)[0]
                nueva = pegar(im, obj, cajas, rng, prob_color=prob_color if obj["clase"] in ids_color else 0.0,
                              objeto=nombres.get(obj["clase"], ""))
                if nueva is None:
                    sin_hueco += 1
                    continue
                cajas.append(nueva)
                pegadas[nombres.get(nueva[0], nueva[0])] += 1
        im, cajas = GEOMETRIAS[geos[k]](im, cajas, rng)
        im = LUCES[luces[k]](im, rng)
        im = CALIDADES[calidades[k]](im, rng)
        condiciones[f"geometria:{geos[k]}"] += 1
        condiciones[f"luz:{luces[k]}"] += 1
        condiciones[f"calidad:{calidades[k]}"] += 1
        salida = f"{PREFIJO}_{org.stem}_{k:04d}"
        cv2.imwrite(str(di / f"{salida}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        escribir_cajas(dl / f"{salida}.txt", cajas, w, h)

    return {"generadas": n, "origenes": len(origenes),
            "recortes_por_clase": {nombres.get(c, c): v for c, v in sorted(por_clase.items())},
            "objetos_pegados": dict(pegadas), "recoloreados": dict(colores),
            "condiciones": dict(condiciones), "sin_hueco": sin_hueco}
