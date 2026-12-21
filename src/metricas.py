"""Métricas propias.

1) Detección (por imagen): precisión, recall y AP@0.5 por clase. Sirve para evaluar
   CUALQUIER modelo con las mismas reglas, incluido el preentrenado de COCO, cuyas
   clases no coinciden con las nuestras (model.val() no se puede usar con él).
2) Eventos (por vídeo): de las incidencias reales anotadas a mano, cuántas generan
   aviso, y cuántos avisos falsos salen por cada 10 minutos. Es la medida de éxito del caso.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

Caja = tuple[float, float, float, float]  # x1, y1, x2, y2 en píxeles


def iou(a: Caja, b: Caja) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def leer_etiquetas_yolo(ruta: str | Path, ancho: int, alto: int) -> list[tuple[int, Caja]]:
    """Lee un .txt YOLO (cls cx cy w h normalizados) y devuelve cajas en píxeles."""
    ruta = Path(ruta)
    if not ruta.exists():
        return []
    salida = []
    for linea in ruta.read_text().splitlines():
        partes = linea.split()
        if len(partes) < 5:
            continue
        c, cx, cy, w, h = int(partes[0]), *map(float, partes[1:5])
        salida.append((c, ((cx - w / 2) * ancho, (cy - h / 2) * alto, (cx + w / 2) * ancho, (cy + h / 2) * alto)))
    return salida


def _ap(recalls: list[float], precisiones: list[float]) -> float:
    """AP con interpolación de todos los puntos (como VOC 2010+/COCO a un IoU)."""
    r = [0.0] + recalls + [1.0]
    p = [1.0] + precisiones + [0.0]
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    return sum((r[i + 1] - r[i]) * p[i + 1] for i in range(len(r) - 1))


@dataclass
class ResultadoClase:
    clase: str
    n_reales: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    ap50: float


def evaluar_detecciones(predicciones: dict[str, list[tuple[int, float, Caja]]],
                        reales: dict[str, list[tuple[int, Caja]]],
                        nombres: dict[int, str], umbral_conf: float = 0.5, umbral_iou: float = 0.5):
    """predicciones[img] = [(clase, conf, caja)], reales[img] = [(clase, caja)].

    Devuelve (lista de ResultadoClase, errores) donde errores[img] = {"fp": [...], "fn": [...]}
    a `umbral_conf`, para construir la galería de errores ilustrados.
    """
    resultados = []
    errores: dict[str, dict[str, list]] = defaultdict(lambda: {"fp": [], "fn": []})
    imagenes = set(predicciones) | set(reales)

    for c, nombre in nombres.items():
        n_reales = sum(1 for img in imagenes for (cr, _) in reales.get(img, []) if cr == c)
        # --- curva P/R para AP (todas las confianzas) ---
        lista = sorted(((conf, img, caja) for img in imagenes
                        for (cp, conf, caja) in predicciones.get(img, []) if cp == c), key=lambda x: -x[0])
        usados: dict[str, set[int]] = defaultdict(set)
        tps = []
        for conf, img, caja in lista:
            gts = [(i, g) for i, (cr, g) in enumerate(reales.get(img, [])) if cr == c]
            mejor_i, mejor_iou = None, umbral_iou
            for i, g in gts:
                v = iou(caja, g)
                if v >= mejor_iou and i not in usados[img]:
                    mejor_i, mejor_iou = i, v
            if mejor_i is not None:
                usados[img].add(mejor_i)
                tps.append(1)
            else:
                tps.append(0)
        acum_tp = acum_fp = 0
        recs, precs = [], []
        for t in tps:
            acum_tp += t
            acum_fp += 1 - t
            recs.append(acum_tp / n_reales if n_reales else 0.0)
            precs.append(acum_tp / (acum_tp + acum_fp))
        ap = _ap(recs, precs) if n_reales else 0.0

        # --- P y R al umbral de trabajo + errores ---
        tp = fp = 0
        for img in imagenes:
            gts = [g for (cr, g) in reales.get(img, []) if cr == c]
            preds = sorted([(conf, caja) for (cp, conf, caja) in predicciones.get(img, [])
                            if cp == c and conf >= umbral_conf], key=lambda x: -x[0])
            emparejados = set()
            for conf, caja in preds:
                cand = [(iou(caja, g), i) for i, g in enumerate(gts) if i not in emparejados]
                v, i = max(cand, default=(0.0, None))
                if i is not None and v >= umbral_iou:
                    emparejados.add(i)
                    tp += 1
                else:
                    fp += 1
                    errores[img]["fp"].append((nombre, conf, caja))
            for i, g in enumerate(gts):
                if i not in emparejados:
                    errores[img]["fn"].append((nombre, g))
        fn = n_reales - tp
        resultados.append(ResultadoClase(nombre, n_reales, tp, fp, fn,
                                         tp / (tp + fp) if tp + fp else 0.0,
                                         tp / n_reales if n_reales else 0.0, ap))
    return resultados, dict(errores)


def resumen(resultados: list[ResultadoClase]) -> dict:
    """Media por clase (macro), como el mAP50 de Ultralytics."""
    validas = [r for r in resultados if r.n_reales > 0]
    if not validas:
        return {"precision": 0.0, "recall": 0.0, "mAP50": 0.0}
    n = len(validas)
    return {"precision": sum(r.precision for r in validas) / n,
            "recall": sum(r.recall for r in validas) / n,
            "mAP50": sum(r.ap50 for r in validas) / n}


# ----------------------------------------------------------------------------- eventos
def evaluar_eventos(avisos: list[dict], reales: list[dict], duracion_normal_s: float,
                    tolerancia_s: float = 1.0, niveles=("aviso",)) -> dict:
    """Compara avisos del sistema con incidencias anotadas a mano (data/eventos_test.csv).

    avisos / reales: dicts con video, tipo, inicio_s, fin_s.
    Un evento real se considera DETECTADO si algún aviso del mismo vídeo y tipo se solapa
    con él (con `tolerancia_s` de margen). Un aviso que no se solapa con ningún evento
    real es un FALSO AVISO.
    duracion_normal_s: segundos de vídeo SIN incidencias (para falsos por 10 min).
    """
    avisos = [a for a in avisos if a.get("nivel", "aviso") in niveles]

    def solapa(a, r):
        return (a.get("video") == r.get("video") and a["tipo"] == r["tipo"]
                and a["inicio_s"] <= r["fin_s"] + tolerancia_s and a["fin_s"] >= r["inicio_s"] - tolerancia_s)

    detectados = [r for r in reales if any(solapa(a, r) for a in avisos)]
    perdidos = [r for r in reales if r not in detectados]
    falsos = [a for a in avisos if not any(solapa(a, r) for r in reales)]
    minutos = max(duracion_normal_s, 1e-9) / 60
    return {
        "eventos_reales": len(reales),
        "detectados": len(detectados),
        "perdidos": len(perdidos),
        "recall_eventos": len(detectados) / len(reales) if reales else 0.0,
        "avisos_emitidos": len(avisos),
        "falsos_avisos": len(falsos),
        "falsos_por_10min": len(falsos) / minutos * 10,
        "lista_perdidos": perdidos,
        "lista_falsos": falsos,
    }
