"""Procesa el vídeo GRABADO de la webcam de un examen (para evaluar y para la demo).

  python -m src.procesar_video --video data/test_videos/s07_aula.mp4 --pesos weights/best.pt --salida outputs/s07

  --pesos yolo11n.pt        referencia COCO sin entrenar (solo "cell phone" -> movil)
  --sin-pose                solo objetos (sin ausente / mirada / hablar)
  --sin-regla-temporal      cada detección suelta cuenta como aviso (para comparar)
  --difuminar               pixela las caras en el vídeo anotado y los clips
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import yaml

from src.analizador import Analizador
from src.salidas import EscritorVideo, abrir_csv_detecciones, guardar_resultados, recortar_clips

RAIZ = Path(__file__).resolve().parents[1]


def procesar_video(video, pesos: str, salida, cfg_avisos=RAIZ / "configs/avisos.yaml", imgsz: int = 640,
                   stride: int = 1, usar_pose: bool = True, difuminar_caras: bool = False,
                   sin_regla_temporal: bool = False, device=None, guardar_video: bool = True, progreso=None) -> dict:
    """stride: procesa 1 de cada `stride` fotogramas. Los tiempos se miden en segundos del
    vídeo, así que las duraciones no dependen del stride. progreso: callback f(fraccion)."""
    cfg = yaml.safe_load(Path(cfg_avisos).read_text(encoding="utf-8"))
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se puede abrir el vídeo: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    ancho, alto = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    an = Analizador(pesos, cfg, imgsz=imgsz, device=device, usar_pose=usar_pose,
                    difuminar_caras=difuminar_caras, sin_regla_temporal=sin_regla_temporal)
    ruta_video = salida / "video_anotado.mp4"
    esc = EscritorVideo(ruta_video, fps / stride, ancho, alto) if guardar_video else None
    f_det, w_det = abrir_csv_detecciones(salida / "detecciones.csv")

    idx = 0
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            anotado, filas, _ = an.procesar(frame, idx / fps)
            w_det.writerows(filas)
            if esc:
                esc.escribir(anotado)
        idx += 1
        if progreso and total:
            progreso(min(idx / total, 1.0))
    t_total = time.perf_counter() - t0
    cap.release()
    f_det.close()
    if esc:
        esc.cerrar()

    avisos = an.cerrar()
    duracion = idx / fps
    rend = {"video": Path(video).name, "pesos": str(pesos), "imgsz": imgsz, "stride": stride, "pose": usar_pose,
            "sin_regla_temporal": sin_regla_temporal, "duracion_video_s": round(duracion, 2),
            **an.rendimiento(), "fps_pipeline": round(len(an.latencias) / max(t_total, 1e-6), 1),
            "fps_objetivo": cfg.get("fps_objetivo", 10)}
    resumen = guardar_resultados(salida, Path(video).name, avisos, duracion, rend)
    clips = recortar_clips(ruta_video, avisos, salida / "clips", cfg.get("clip_margen_s", 1.0)) if guardar_video else []
    return {"video_anotado": str(ruta_video) if guardar_video else None, "avisos": [a.a_dict() for a in avisos],
            "clips": clips, "resumen": resumen, "rendimiento": rend, "carpeta": str(salida)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--pesos", default="weights/best.pt")
    ap.add_argument("--salida", default="outputs/video")
    ap.add_argument("--config", default=str(RAIZ / "configs/avisos.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--sin-pose", action="store_true")
    ap.add_argument("--difuminar", action="store_true")
    ap.add_argument("--sin-regla-temporal", action="store_true")
    ap.add_argument("--device", default=None, help="cpu, 0 (GPU)...")
    a = ap.parse_args()
    res = procesar_video(a.video, a.pesos, a.salida, a.config, a.imgsz, a.stride, not a.sin_pose,
                         a.difuminar, a.sin_regla_temporal, a.device)
    print(json.dumps({"resumen": res["resumen"], "rendimiento": res["rendimiento"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
