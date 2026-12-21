"""Envoltorio de Ultralytics con la misma interfaz para el modelo COCO (referencia),
el modelo ajustado (movil, auriculares, papel), RT-DETR y YOLO-pose (persona, cabeza, manos)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Nombre de clase del modelo -> tipo que entiende el sistema.
# COCO solo trae "cell phone" (clase 67): el modelo preentrenado es la referencia para el
# móvil, pero no sabe nada de auriculares ni de papel (por eso hay que entrenar).
MAPA_CLASES = {
    "cell phone": "movil", "movil": "movil", "phone": "movil", "mobile phone": "movil",
    "auriculares": "auriculares", "headphones": "auriculares", "earphones": "auriculares", "earbuds": "auriculares",
    "papel": "papel", "paper": "papel",
}
TIPOS_OBJETO = ("movil", "auriculares", "papel")

# Índices de los puntos clave COCO de YOLO-pose
NARIZ, OJO_I, OJO_D, OREJA_I, OREJA_D = 0, 1, 2, 3, 4
HOMBRO_I, HOMBRO_D, MUNECA_I, MUNECA_D = 5, 6, 9, 10


@dataclass
class Persona:
    caja: tuple[float, float, float, float]
    kxy: np.ndarray            # (17, 2)
    kconf: np.ndarray | None   # (17,)
    conf: float = 1.0

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.caja
        return (x2 - x1) * (y2 - y1)


def _cargar(pesos: str):
    from ultralytics import RTDETR, YOLO
    return RTDETR(pesos) if "rtdetr" in str(pesos).lower() else YOLO(pesos)


class Detector:
    def __init__(self, pesos: str, imgsz: int = 640, conf_min: float = 0.25,
                 pose_pesos: str | None = None, device: str | None = None):
        self.modelo = _cargar(pesos)
        self.imgsz = imgsz
        self.conf_min = conf_min
        self.device = device
        self.clases = {i: MAPA_CLASES[n] for i, n in self.modelo.names.items() if n in MAPA_CLASES}
        if not self.clases:
            raise ValueError(f"El modelo {pesos} no tiene ninguna de las clases {TIPOS_OBJETO}. Clases: {list(self.modelo.names.values())[:10]}...")
        self.pose = _cargar(pose_pesos) if pose_pesos else None

    def objetos(self, frame) -> list[tuple[str, float, tuple[float, float, float, float]]]:
        """[(tipo, conf, (x1, y1, x2, y2))] solo de las clases útiles."""
        r = self.modelo.predict(frame, imgsz=self.imgsz, conf=self.conf_min, classes=list(self.clases),
                                device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        return [(self.clases[c], float(p), tuple(map(float, b))) for b, p, c in zip(xyxy, conf, cls) if c in self.clases]

    def personas(self, frame, conf: float = 0.4) -> list[Persona]:
        if self.pose is None:
            return []
        r = self.pose.predict(frame, imgsz=self.imgsz, conf=conf, device=self.device, verbose=False)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return []
        kxy = r.keypoints.xy.cpu().numpy()
        kconf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else [None] * len(kxy)
        cajas = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        return [Persona(tuple(map(float, c)), k, kc, float(pc)) for c, k, kc, pc in zip(cajas, kxy, kconf, confs)]


def giro_cabeza(p: Persona, min_conf: float = 0.5) -> tuple[float, float] | None:
    """Estimación simple del giro horizontal de la cabeza respecto a la webcam.

    giro = desplazamiento de la nariz respecto al punto medio de los ojos, normalizado
    por la distancia entre ojos (≈0 mirando a la pantalla; crece al girar). Si un ojo no
    es visible pero la nariz y el otro sí, la cabeza está muy girada (giro = 1).
    Devuelve (|giro|, confianza media de los puntos usados) o None si no se puede medir
    (p. ej. de espaldas). Es una heurística: se valida con datos (notebook 05).
    """
    if p.kconf is None:
        return None
    c = p.kconf
    if c[NARIZ] < min_conf:
        return None
    if c[OJO_I] >= min_conf and c[OJO_D] >= min_conf:
        medio = (p.kxy[OJO_I][0] + p.kxy[OJO_D][0]) / 2
        dist = abs(p.kxy[OJO_I][0] - p.kxy[OJO_D][0]) + 1e-6
        return min(abs(p.kxy[NARIZ][0] - medio) / dist, 1.0), float((c[NARIZ] + c[OJO_I] + c[OJO_D]) / 3)
    if c[OJO_I] >= min_conf or c[OJO_D] >= min_conf:
        return 1.0, float((c[NARIZ] + max(c[OJO_I], c[OJO_D])) / 2)
    return None


def movil_en_uso(caja_movil, p: Persona | None, dist_rel: float = 0.6, min_conf: float = 0.3) -> bool | None:
    """¿El móvil está en la mano o junto a la cara? (un móvil quieto en la mesa no distrae).

    Cerca = la distancia del centro del móvil a una muñeca o a la nariz es menor que
    `dist_rel` × ancho de hombros (escala que se adapta a lo cerca que esté la persona).
    Devuelve None si no hay pose fiable para decidirlo.
    """
    if p is None or p.kconf is None:
        return None
    c, k = p.kconf, p.kxy
    if min(c[HOMBRO_I], c[HOMBRO_D]) >= min_conf:
        escala = abs(k[HOMBRO_I][0] - k[HOMBRO_D][0])
    else:
        x1, _, x2, _ = p.caja
        escala = (x2 - x1) * 0.6
    if escala < 1:
        return None
    cx, cy = (caja_movil[0] + caja_movil[2]) / 2, (caja_movil[1] + caja_movil[3]) / 2
    puntos = [k[i] for i in (MUNECA_I, MUNECA_D, NARIZ) if c[i] >= min_conf]
    if not puntos:
        return None
    dmin = min(((cx - x) ** 2 + (cy - y) ** 2) ** 0.5 for x, y in puntos)
    return bool(dmin <= dist_rel * escala)
