"""¿Está hablando? Estimación SIN AUDIO a partir del movimiento de la boca.

No usa un modelo nuevo: con los puntos de YOLO-pose (nariz y ojos) se sitúa la zona de
la boca y se mide cuánto cambia entre fotogramas. Para no confundir hablar con mover la
cabeza, se resta el cambio de una zona de referencia (la frente), que se mueve con la
cabeza pero no al hablar.

    actividad = cambio(boca) - cambio(frente)       (0-255, media de |diferencia|)

Hablar produce actividad alta y SOSTENIDA (la boca se abre y cierra varias veces por
segundo); por eso se promedia en una ventana de ~1 s. Masticar o bostezar también mueven
la boca: son los negativos difíciles que hay que grabar (limitación documentada).
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from src.detector import NARIZ, OJO_D, OJO_I, Persona

TAM = (32, 16)  # tamaño fijo de los recortes (ancho, alto) para comparar


def _recorte(gris: np.ndarray, cx: float, cy: float, w: float, h: float):
    x1, y1, x2, y2 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
    H, W = gris.shape
    if x1 < 0 or y1 < 0 or x2 > W or y2 > H or x2 - x1 < 6 or y2 - y1 < 4:
        return None
    r = cv2.resize(gris[y1:y2, x1:x2], TAM, interpolation=cv2.INTER_AREA).astype(np.float32)
    return r - r.mean()  # quita cambios de brillo global


def zonas_cara(p: Persona, min_conf: float = 0.5):
    """(boca, frente) como (cx, cy, w, h) en píxeles, o None si la cara no se ve de frente."""
    if p.kconf is None or min(p.kconf[NARIZ], p.kconf[OJO_I], p.kconf[OJO_D]) < min_conf:
        return None
    nariz, oi, od = p.kxy[NARIZ], p.kxy[OJO_I], p.kxy[OJO_D]
    d = float(np.hypot(*(oi - od)))
    if d < 8:
        return None
    ojos = (oi + od) / 2
    boca = (nariz[0], nariz[1] + 0.55 * d, 1.1 * d, 0.6 * d)
    frente = (ojos[0], ojos[1] - 0.6 * d, 1.1 * d, 0.5 * d)
    return boca, frente


class EstimadorHabla:
    def __init__(self, ventana_s: float = 1.0, umbral: float = 6.0):
        self.ventana_s = ventana_s
        self.umbral = umbral
        self._prev = None            # (recorte_boca, recorte_frente)
        self._hist: deque = deque()  # (t, actividad)

    def reiniciar(self):
        self._prev = None
        self._hist.clear()

    def actualizar(self, frame: np.ndarray, t: float, p: Persona | None):
        """Devuelve (habla: bool, actividad_media: float, caja_boca) o None si no se puede medir."""
        z = zonas_cara(p) if p is not None else None
        if z is None:
            self.reiniciar()
            return None
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        boca, frente = _recorte(gris, *z[0]), _recorte(gris, *z[1])
        if boca is None or frente is None:
            self.reiniciar()
            return None
        if self._prev is not None:
            act = float(np.abs(boca - self._prev[0]).mean() - np.abs(frente - self._prev[1]).mean())
            self._hist.append((t, max(act, 0.0)))
        self._prev = (boca, frente)
        while self._hist and t - self._hist[0][0] > self.ventana_s:
            self._hist.popleft()
        if len(self._hist) < 3:
            return None
        media = float(np.mean([a for _, a in self._hist]))
        cx, cy, w, h = z[0]
        caja = (int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2))
        return media >= self.umbral, media, caja
