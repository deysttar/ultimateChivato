"""Escritura de resultados comunes a la webcam y a los vídeos grabados."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.sesion import resumen_sesion


class EscritorVideo:
    """H.264 con imageio-ffmpeg (se ve en el navegador); si no está, mp4v de OpenCV."""

    def __init__(self, ruta: Path, fps: float, ancho: int, alto: int):
        self.ruta = Path(ruta)
        self.w, self.h = ancho - ancho % 2, alto - alto % 2
        try:
            import imageio.v2 as imageio
            self._iio = imageio.get_writer(str(ruta), fps=fps, codec="libx264", quality=7,
                                           macro_block_size=2, ffmpeg_log_level="error")
            self._cv = None
        except Exception:
            self._iio = None
            self._cv = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), fps, (self.w, self.h))

    def escribir(self, frame_bgr: np.ndarray) -> None:
        f = frame_bgr[: self.h, : self.w]
        if self._iio is not None:
            self._iio.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        else:
            self._cv.write(f)

    def cerrar(self) -> None:
        if self._iio is not None:
            self._iio.close()
        else:
            self._cv.release()


CAMPOS_DET = ["t", "tipo", "conf", "cuenta", "x1", "y1", "x2", "y2"]
CAMPOS_AVISOS = ["video", "tipo", "nivel", "inicio_s", "fin_s", "duracion_s", "conf_media", "conf_max", "n_fotogramas"]


def abrir_csv_detecciones(ruta: Path):
    f = open(ruta, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=CAMPOS_DET, extrasaction="ignore")
    w.writeheader()
    return f, w


def guardar_resultados(carpeta: Path, nombre_video: str, avisos, duracion_s: float, rendimiento: dict) -> dict:
    """Escribe avisos.csv, resumen.json y rendimiento.json. Devuelve el resumen."""
    filas = [{"video": nombre_video, **a.a_dict()} for a in avisos]
    with open(carpeta / "avisos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_AVISOS)
        w.writeheader()
        w.writerows(filas)
    resumen = resumen_sesion(filas, duracion_s)
    (carpeta / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    (carpeta / "rendimiento.json").write_text(json.dumps(rendimiento, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen


def recortar_clips(video_anotado: Path, avisos, carpeta: Path, margen: float) -> list[str]:
    carpeta.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_anotado))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rutas = []
    for i, a in enumerate(avisos, 1):
        ruta = carpeta / f"aviso_{i:03d}_{a.tipo}_{a.nivel}.mp4"
        ini, fin = max(0.0, a.inicio_s - margen), a.fin_s + margen
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(ini * fps))
        esc = EscritorVideo(ruta, fps, w, h)
        for _ in range(int((fin - ini) * fps)):
            ok, f = cap.read()
            if not ok:
                break
            esc.escribir(f)
        esc.cerrar()
        rutas.append(str(ruta))
    cap.release()
    return rutas
