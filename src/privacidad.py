"""Privacidad: difuminar cabezas en todo lo que se muestra (vídeo anotado y clips).

Fuente principal: puntos clave de YOLO-pose (nariz, ojos, orejas). Funciona aunque la
cara no esté de frente, que es lo habitual con cámara alta. Si no hay modelo de pose,
se usa el detector de caras Haar de OpenCV como respaldo (peor con cabezas giradas).
"""
from __future__ import annotations

import cv2
import numpy as np

CABEZA = [0, 1, 2, 3, 4]  # índices COCO: nariz, ojo izq., ojo der., oreja izq., oreja der.


def caja_cabeza(kxy: np.ndarray, kconf: np.ndarray | None, caja_persona=None, min_conf: float = 0.3):
    """Caja aproximada de la cabeza a partir de los puntos clave de una persona."""
    pts = [kxy[i] for i in CABEZA if (kconf is None or kconf[i] >= min_conf) and kxy[i][0] > 0 and kxy[i][1] > 0]
    if len(pts) >= 2:
        pts = np.array(pts)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        lado = max(x2 - x1, y2 - y1, 1.0)
        m = lado * 0.9 + 12  # margen: los puntos son ojos/orejas, la cabeza es mayor
        return int(x1 - m), int(y1 - m * 1.3), int(x2 + m), int(y2 + m)
    if caja_persona is not None:  # sin puntos fiables: parte superior de la persona
        x1, y1, x2, y2 = caja_persona
        alto = y2 - y1
        return int(x1), int(y1), int(x2), int(y1 + alto * 0.28)
    return None


_haar = None


def cajas_cara_haar(frame: np.ndarray):
    global _haar
    if _haar is None:
        _haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    caras = _haar.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    return [(int(x - w * .2), int(y - h * .3), int(x + w * 1.2), int(y + h * 1.2)) for (x, y, w, h) in caras]


def difuminar(frame: np.ndarray, cajas) -> np.ndarray:
    """Pixelado fuerte (irreversible a la vista) dentro de cada caja."""
    alto, ancho = frame.shape[:2]
    for c in cajas:
        if c is None:
            continue
        x1, y1, x2, y2 = max(0, c[0]), max(0, c[1]), min(ancho, c[2]), min(alto, c[3])
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        roi = frame[y1:y2, x1:x2]
        peq = cv2.resize(roi, (max(1, (x2 - x1) // 24), max(1, (y2 - y1) // 24)), interpolation=cv2.INTER_AREA)
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(cv2.resize(peq, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST), (0, 0), 8)
    return frame
