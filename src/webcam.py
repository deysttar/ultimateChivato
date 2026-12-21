"""Examen vigilado EN DIRECTO con la webcam del portátil.

  python -m src.webcam                                   # modelo weights/best.pt, cámara 0
  python -m src.webcam --pesos yolo11n.pt                # referencia COCO
  python -m src.webcam --solo-grabar --salida data/raw_videos/s01_byron_casa.mp4
                                                         # grabar una sesión para el dataset (sin modelo)
Teclas:  q / Esc  terminar     p  pausar / reanudar

Al terminar guarda en outputs/sesion_<fecha>/: avisos.csv, resumen.json (incidencias por
tipo, % sin incidencias...), rendimiento.json (FPS y latencia en ESTE equipo), capturas de cada aviso
y, con --grabar, el vídeo anotado. Nada sale del ordenador.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import yaml

RAIZ = Path(__file__).resolve().parents[1]


def solo_grabar(camara: int, salida: Path, ancho: int, alto: int) -> None:
    from src.salidas import EscritorVideo
    cap = cv2.VideoCapture(camara)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("No se puede abrir la webcam")
    salida.parent.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    esc = EscritorVideo(salida, fps, frame.shape[1], frame.shape[0])
    t0 = time.perf_counter()
    while ok:
        esc.escribir(frame)
        vista = frame.copy()
        cv2.circle(vista, (20, 20), 8, (0, 0, 255), -1)
        cv2.putText(vista, f"GRABANDO {time.perf_counter() - t0:5.0f}s  (q para parar)", (36, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("Grabacion", vista)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
        ok, frame = cap.read()
    esc.cerrar()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Guardado {salida} ({time.perf_counter() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--pesos", default=str(RAIZ / "weights/best.pt"))
    ap.add_argument("--config", default=str(RAIZ / "configs/avisos.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--ancho", type=int, default=1280)
    ap.add_argument("--alto", type=int, default=720)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--sin-pose", action="store_true")
    ap.add_argument("--difuminar", action="store_true", help="pixela la cara (para grabar la demo)")
    ap.add_argument("--grabar", action="store_true", help="guarda el vídeo anotado")
    ap.add_argument("--solo-grabar", action="store_true", help="graba sin modelo (para crear el dataset)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    if a.solo_grabar:
        if not a.salida:
            raise SystemExit("Indica --salida data/raw_videos/sNN_nombre_lugar.mp4")
        return solo_grabar(a.camara, Path(a.salida), a.ancho, a.alto)

    from src.analizador import Analizador
    from src.salidas import EscritorVideo, guardar_resultados

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    carpeta = Path(a.salida or RAIZ / "outputs" / f"sesion_{datetime.now():%Y%m%d_%H%M%S}")
    (carpeta / "capturas").mkdir(parents=True, exist_ok=True)
    an = Analizador(a.pesos, cfg, imgsz=a.imgsz, device=a.device, usar_pose=not a.sin_pose, difuminar_caras=a.difuminar)

    cap = cv2.VideoCapture(a.camara)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.ancho)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.alto)
    if not cap.isOpened():
        raise SystemExit("No se puede abrir la webcam")
    esc = None
    fps_ema, t_prev, pausado, n_capturas = 0.0, None, False, 0
    t0 = time.perf_counter()
    print("Vigilancia en marcha. q = terminar, p = pausa")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ahora = time.perf_counter()
        t = ahora - t0
        if not pausado:
            anotado, _, nuevos = an.procesar(frame, t)
            if t_prev is not None:
                fps_ema = 0.9 * fps_ema + 0.1 / max(ahora - t_prev, 1e-6) if fps_ema else 1 / max(ahora - t_prev, 1e-6)
            t_prev = ahora
            objetivo = cfg.get("fps_objetivo", 10)
            color = (100, 180, 60) if fps_ema >= objetivo else (40, 40, 220)
            cv2.putText(anotado, f"{fps_ema:4.1f} FPS (objetivo {objetivo})", (anotado.shape[1] - 260, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
            for tipo in nuevos:   # captura al empezar cada incidencia
                n_capturas += 1
                cv2.imwrite(str(carpeta / "capturas" / f"{n_capturas:03d}_{tipo}_{t:06.1f}s.jpg"), anotado)
            if a.grabar:
                if esc is None:
                    esc = EscritorVideo(carpeta / "video_anotado.mp4", cfg.get("fps_objetivo", 10), anotado.shape[1], anotado.shape[0])
                esc.escribir(anotado)
        else:
            anotado = frame
            cv2.putText(anotado, "PAUSA (p para seguir)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)
        cv2.imshow("Examen por webcam", anotado)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("p"):
            pausado = not pausado
    duracion = time.perf_counter() - t0
    cap.release()
    cv2.destroyAllWindows()
    if esc:
        esc.cerrar()

    avisos = an.cerrar()
    rend = {"modo": "webcam en directo", "pesos": str(a.pesos), "imgsz": a.imgsz, "pose": not a.sin_pose,
            "duracion_s": round(duracion, 1), **an.rendimiento(),
            "fps_reales": round(len(an.latencias) / max(duracion, 1e-6), 1), "fps_objetivo": cfg.get("fps_objetivo", 10)}
    resumen = guardar_resultados(carpeta, "webcam", avisos, duracion, rend)
    print(json.dumps({"resumen": resumen, "rendimiento": rend}, indent=2, ensure_ascii=False))
    print(f"\nResultados en {carpeta}")


if __name__ == "__main__":
    main()
