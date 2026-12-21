"""Interfaz web de supervisión en directo.

    python -m web.servidor              (desde la carpeta del proyecto)
    → abrir http://localhost:8600 en Chrome

El navegador captura la webcam y envía cada fotograma (JPEG) a /api/frame. Aquí se
analiza con el mismo núcleo que los vídeos grabados (objetos + pose + boca + regla
temporal de configs/avisos.yaml) y se devuelven las cajas, las incidencias y el índice
de riesgo (src/riesgo.py). Nada se guarda en disco: las capturas viven en el navegador
hasta que el docente descarga el informe.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # también con `python web/servidor.py`

from src.avisos import MotorAvisos
from src.boca import EstimadorHabla
from src.detector import MAPA_CLASES, Detector, _cargar
from src.posturas import detecciones_frame, persona_principal
from src.riesgo import MENSAJES, TITULOS, calcular_riesgo
from src.sesion import resumen_sesion

RAIZ = Path(__file__).resolve().parents[1]
ESTATICOS = Path(__file__).resolve().parent / "static"
CFG_BASE = yaml.safe_load((RAIZ / "configs" / "avisos.yaml").read_text(encoding="utf-8"))
TIPOS = ["movil", "papel", "auriculares", "mirada", "hablar", "ausente"]
CARPETA_PESOS = RAIZ / "weights"

# Nombres legibles de los pesos que genera el proyecto (notebook 03 → weights/<experimento>.pt)
NOMBRES_MODELO = {
    "best": "Modelo elegido (best.pt)",
    "ft_propios": "Entrenado · solo sesiones propias",
    "ft_propios_sinteticos": "Entrenado · propios + sintéticos",
    "ft_propios_s": "Entrenado · YOLO11s (más grande)",
    "ft_propios_publicos": "Entrenado · propios + públicos",
    "ft_rtdetr_propios": "Entrenado · RT-DETR",
    "yolo11n": "Referencia COCO sin entrenar (solo móvil)",
}


def listar_modelos(activo: Path) -> list[dict]:
    """Pesos de detección en weights/ (se excluyen los de pose)."""
    salida = []
    for f in sorted(CARPETA_PESOS.glob("*.pt"), key=lambda x: (x.stem != "best", -x.stat().st_mtime)):
        if "pose" in f.stem:
            continue
        salida.append({"archivo": f.name, "nombre": NOMBRES_MODELO.get(f.stem, f.stem),
                       "fecha": time.strftime("%d/%m/%Y %H:%M", time.localtime(f.stat().st_mtime)),
                       "mb": round(f.stat().st_size / 1e6, 1), "activo": f.resolve() == activo.resolve()})
    return salida


class Supervision:
    """Una sesión de examen: el modelo se carga una vez y el estado se reinicia en cada inicio."""

    def __init__(self, pesos: Path, pose: Path | None, imgsz: int = 640):
        self.pesos = Path(pesos)
        self.det = Detector(str(pesos), imgsz=imgsz, conf_min=CFG_BASE["conf_bajo"],
                            pose_pesos=str(pose) if pose else None)
        self.lock = threading.Lock()
        self.iniciar()

    def cambiar_modelo(self, pesos: Path) -> dict:
        """Carga otros pesos de detección (la pose no cambia). Falla si no tiene ninguna clase útil."""
        modelo = _cargar(str(pesos))
        clases = {i: MAPA_CLASES[n] for i, n in modelo.names.items() if n in MAPA_CLASES}
        if not clases:
            raise ValueError(f"{pesos.name} no detecta ninguna de las clases movil, auriculares o papel")
        self.det.modelo, self.det.clases, self.pesos = modelo, clases, Path(pesos)
        return {"archivo": self.pesos.name, "clases": sorted(set(clases.values()))}

    def iniciar(self, conf: float | None = None, usar_pose: bool = True) -> None:
        self.cfg = dict(CFG_BASE)
        if conf is not None:
            self.cfg["conf_bajo"] = float(conf)
            self.cfg["conf_alto"] = max(float(conf), CFG_BASE["conf_alto"])
        self.det.conf_min = self.cfg["conf_bajo"]
        self.usar_pose = usar_pose and self.det.pose is not None
        self.motor = MotorAvisos.desde_config(self.cfg)
        self.habla = (EstimadorHabla(self.cfg.get("habla_ventana_s", 1.0), self.cfg.get("habla_umbral", 6.0))
                      if self.usar_pose and self.cfg.get("habla_activa", True) else None)
        self.incidencias: list[dict] = []
        self.abiertas: dict[str, dict] = {}
        self.latencias: list[float] = []
        self.t_ultimo = 0.0

    # ------------------------------------------------------------------ un fotograma
    def procesar(self, frame: np.ndarray, t: float) -> dict:
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        objetos = self.det.objetos(frame)
        personas = self.det.personas(frame) if self.usar_pose else None
        habla = None
        if self.habla is not None and personas is not None:
            habla = self.habla.actualizar(frame, t, persona_principal(personas, self.cfg.get("persona_conf", 0.5)))
        dets, anot, vistos = detecciones_frame(objetos, personas, self.cfg, habla)
        self.motor.actualizar(t, dets)
        self.latencias.append((time.perf_counter() - t0) * 1000)
        self.t_ultimo = t

        activos = self.motor.activos()
        nuevas = []
        for tipo in activos:
            racha = self.motor._rachas.get(tipo)
            if tipo not in self.abiertas:
                inc = {"id": len(self.incidencias) + 1, "tipo": tipo, "titulo": TITULOS[tipo], "mensaje": MENSAJES[tipo],
                       "inicio_s": round(racha.inicio_s if racha else t, 2), "fin_s": t, "activa": True,
                       "conf_max": 0.0, "nivel": "aviso"}
                self.incidencias.append(inc)
                self.abiertas[tipo] = inc
                nuevas.append(inc["id"])
            inc = self.abiertas[tipo]
            inc["fin_s"] = round(t, 2)
            if racha and racha.confs:
                inc["conf_max"] = round(max(racha.confs), 3)
        for tipo in [k for k in self.abiertas if k not in activos]:
            self.abiertas.pop(tipo)["activa"] = False

        def norm(b):
            return [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)]

        cajas = [{"tipo": tp, "conf": round(c, 3), "caja": norm(b), "cuenta": cuenta, "activo": tp in activos}
                 for tp, c, b, cuenta in vistos]
        cajas += [{"tipo": tp, "conf": None, "caja": norm(b), "texto": texto, "cuenta": True, "activo": tp in activos}
                  for b, texto, tp in anot if b]
        presentes = {d.tipo for d in dets}
        return {"t": round(t, 2), "cajas": cajas, "nuevas": nuevas,
                "senales": {tp: ("alerta" if tp in activos else "detectado" if tp in presentes else "ok") for tp in TIPOS},
                **self.estado()}

    # ------------------------------------------------------------------ resumen
    def _todas(self) -> list[dict]:
        """Incidencias confirmadas (con captura) + dudosas del motor (sin captura)."""
        confirmadas = [{**i, "duracion_s": round(max(0.0, i["fin_s"] - i["inicio_s"]), 1)} for i in self.incidencias]
        dudosas = [{"tipo": a.tipo, "duracion_s": a.duracion_s, "nivel": "dudoso",
                    "inicio_s": a.inicio_s, "fin_s": a.fin_s} for a in self.motor.avisos if a.nivel == "dudoso"]
        return confirmadas + dudosas

    def estado(self) -> dict:
        todas = self._todas()
        lat = np.array(self.latencias[-30:] or [0.0])
        resumen = resumen_sesion([{**i, "nivel": i.get("nivel", "aviso")} for i in todas], max(self.t_ultimo, 1e-6))
        return {"riesgo": calcular_riesgo(todas),
                "incidencias": [i for i in todas if i.get("id")],
                "dudosas": sum(1 for i in todas if i["nivel"] == "dudoso"),
                "pct_sin_incidencias": resumen["pct_sin_incidencias"] if self.t_ultimo > 0 else 100.0,
                "fps": round(1000 / max(float(lat.mean()), 1e-6), 1) if self.latencias else 0.0,
                "latencia_ms": round(float(lat.mean()), 1)}

    def finalizar(self) -> dict:
        self.motor.cerrar_todo()
        for inc in self.abiertas.values():
            inc["activa"] = False
        self.abiertas.clear()
        return {"duracion_s": round(self.t_ultimo, 1), **self.estado()}


def crear_app(sup: Supervision, video_demo: Path | None = None) -> FastAPI:
    app = FastAPI(title="Supervisión de exámenes", docs_url=None, redoc_url=None)

    @app.get("/")
    def inicio():
        return FileResponse(ESTATICOS / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/info")
    def info():
        return {"clases": sorted(set(sup.det.clases.values())), "modelo": sup.pesos.name, "pose": sup.det.pose is not None,
                "conf": CFG_BASE["conf_bajo"], "demo": bool(video_demo and video_demo.exists())}

    @app.get("/api/modelos")
    def modelos():
        return {"modelos": listar_modelos(sup.pesos), "clases": sorted(set(sup.det.clases.values()))}

    @app.post("/api/modelo")
    async def modelo(req: Request):
        archivo = Path((await req.json()).get("archivo", "")).name      # solo nombres dentro de weights/
        ruta = CARPETA_PESOS / archivo
        if not archivo.endswith(".pt") or not ruta.exists():
            raise HTTPException(404, f"No existe weights/{archivo}")

        def trabajo():
            with sup.lock:
                return sup.cambiar_modelo(ruta)
        try:
            return await run_in_threadpool(trabajo)
        except Exception as e:
            raise HTTPException(400, str(e))

    @app.post("/api/iniciar")
    async def iniciar(req: Request):
        d = await req.json()
        with sup.lock:
            sup.iniciar(conf=d.get("conf"), usar_pose=bool(d.get("pose", True)))
        return {"ok": True}

    @app.post("/api/frame")
    async def frame(req: Request):
        datos = await req.body()
        t = float(req.headers.get("x-t", "0"))
        img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "Imagen no válida")

        def trabajo():
            with sup.lock:
                return sup.procesar(img, t)
        return JSONResponse(await run_in_threadpool(trabajo))

    @app.post("/api/finalizar")
    def finalizar():
        with sup.lock:
            return sup.finalizar()

    if video_demo is not None:
        @app.get("/demo.mp4")
        def demo():
            if not video_demo.exists():
                raise HTTPException(404)
            return FileResponse(video_demo, media_type="video/mp4")

    app.mount("/static", StaticFiles(directory=ESTATICOS), name="static")
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", default=str(RAIZ / "weights" / "best.pt"))
    ap.add_argument("--pose", default=str(RAIZ / "weights" / "yolo11n-pose.pt"), help="'' para no usar pose")
    ap.add_argument("--puerto", type=int, default=8600)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--demo", default="", help="vídeo local que se puede analizar desde la web (?demo=1)")
    a = ap.parse_args()
    import uvicorn
    sup = Supervision(Path(a.pesos), Path(a.pose) if a.pose else None)
    print(f"Modelo: {a.pesos} · clases {list(sup.det.clases.values())} · pose: {bool(a.pose)}")
    print(f"Abre http://localhost:{a.puerto} en Chrome")
    uvicorn.run(crear_app(sup, Path(a.demo) if a.demo else None), host=a.host, port=a.puerto, log_level="warning")


if __name__ == "__main__":
    main()
