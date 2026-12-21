"""Núcleo común para la webcam en directo y para vídeos grabados: un fotograma entra,
sale el fotograma anotado y se actualizan los avisos."""
from __future__ import annotations

import time

import cv2
import numpy as np

from src.avisos import MotorAvisos
from src.boca import EstimadorHabla
from src.detector import Detector
from src.posturas import detecciones_frame, persona_principal
from src.privacidad import caja_cabeza, cajas_cara_haar, difuminar

COLORES = {"movil": (46, 87, 228), "auriculares": (0, 165, 255), "papel": (0, 200, 200),
           "mirada": (200, 90, 255), "ausente": (60, 60, 230), "hablar": (255, 140, 0)}  # BGR
NOMBRES = {"movil": "MOVIL", "auriculares": "AURICULARES", "papel": "PAPEL",
           "mirada": "MIRANDO FUERA", "ausente": "AUSENTE", "hablar": "HABLANDO"}
VERDE, GRIS, ROJO = (100, 180, 60), (150, 150, 150), (40, 40, 220)


class Analizador:
    def __init__(self, pesos: str, cfg: dict, imgsz: int = 640, device=None, usar_pose: bool = True,
                 difuminar_caras: bool = False, sin_regla_temporal: bool = False,
                 pose_pesos: str = "yolo11n-pose.pt"):
        self.cfg = cfg
        self.usar_pose = usar_pose
        self.difuminar = difuminar_caras
        necesita_pose = usar_pose or difuminar_caras
        self.det = Detector(pesos, imgsz=imgsz, conf_min=cfg["conf_bajo"],
                            pose_pesos=pose_pesos if necesita_pose else None, device=device)
        self.motor = MotorAvisos.desde_config(cfg, sin_regla_temporal=sin_regla_temporal)
        self.habla = (EstimadorHabla(cfg.get("habla_ventana_s", 1.0), cfg.get("habla_umbral", 6.0))
                      if usar_pose and cfg.get("habla_activa", True) else None)
        self.latencias: list[float] = []
        self._activos_prev: set[str] = set()

    def procesar(self, frame: np.ndarray, t: float):
        """Devuelve (frame_anotado, filas_de_deteccion, nuevos_avisos_activos)."""
        t0 = time.perf_counter()
        objetos = self.det.objetos(frame)
        personas = self.det.personas(frame) if self.det.pose is not None else None
        self.latencias.append((time.perf_counter() - t0) * 1000)

        pose = personas if self.usar_pose else None
        habla = None
        if self.habla is not None and pose is not None:
            habla = self.habla.actualizar(frame, t, persona_principal(pose, self.cfg.get("persona_conf", 0.5)))
        dets, anot, vistos = detecciones_frame(objetos, pose, self.cfg, habla)
        self.motor.actualizar(t, dets)
        activos = self.motor.activos()
        nuevos = activos - self._activos_prev
        self._activos_prev = activos

        if self.difuminar:
            cajas = [caja_cabeza(p.kxy, p.kconf, p.caja) for p in personas] if personas else cajas_cara_haar(frame)
            frame = difuminar(frame, cajas)
        frame = self._pintar(frame, vistos, anot, activos, t)
        filas = [{"t": round(t, 3), "tipo": tipo, "conf": round(c, 4), "cuenta": cuenta,
                  "x1": round(b[0], 1), "y1": round(b[1], 1), "x2": round(b[2], 1), "y2": round(b[3], 1)}
                 for tipo, c, b, cuenta in vistos]
        filas += [{"t": round(t, 3), "tipo": d.tipo, "conf": round(d.conf, 4), "cuenta": True}
                  for d in dets if d.caja is None]
        if habla is not None:
            filas.append({"t": round(t, 3), "tipo": "actividad_boca", "conf": round(habla[1], 3), "cuenta": habla[0]})
        return frame, filas, nuevos

    def _pintar(self, frame, vistos, anot, activos, t):
        for tipo, conf, (x1, y1, x2, y2), cuenta in vistos:
            c = COLORES.get(tipo, (255, 255, 255)) if cuenta else GRIS
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
            etiqueta = f"{tipo} {conf:.2f}" + ("" if cuenta else " (no cuenta)")
            (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (int(x1), int(y1) - th - 6), (int(x1) + tw + 6, int(y1)), c, -1)
            cv2.putText(frame, etiqueta, (int(x1) + 3, int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for caja, texto, tipo in anot:
            if caja:
                c = COLORES.get(tipo, (255, 255, 255))
                cv2.rectangle(frame, caja[:2], caja[2:], c, 2)
                cv2.putText(frame, texto, (caja[0], caja[3] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        # Barra de estado
        h, w = frame.shape[:2]
        estado = " + ".join(NOMBRES.get(a, a) for a in sorted(activos)) if activos else "SIN INCIDENCIAS"
        color = ROJO if activos else VERDE
        cv2.rectangle(frame, (0, 0), (w, 34), (25, 25, 25), -1)
        cv2.circle(frame, (18, 17), 8, color, -1)
        mins, segs = divmod(int(t), 60)
        cv2.putText(frame, f"{estado}   {mins:02d}:{segs:02d}   incidencias: {len(self.motor.avisos) + len(activos)}",
                    (34, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if activos:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), ROJO, 6)
        return frame

    def cerrar(self):
        return self.motor.cerrar_todo()

    def rendimiento(self) -> dict:
        lat = np.array(self.latencias[3:] or self.latencias or [0.0])  # sin calentamiento
        return {"fotogramas": len(self.latencias), "latencia_ms_media": round(float(lat.mean()), 1),
                "latencia_ms_p95": round(float(np.percentile(lat, 95)), 1),
                "fps_modelo": round(1000 / max(float(lat.mean()), 1e-6), 1)}
