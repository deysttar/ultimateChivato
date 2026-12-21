"""Genera los datos sintéticos EN EL PORTÁTIL (sin Colab) y los empaqueta para subirlos.

    python -m src.sinteticos_local --zips "%USERPROFILE%\\Downloads" --n 500

1. Convierte los zips de Roboflow (COCO o YOLOv11) y reparte por sesión con
   configs/particiones.yaml (los sintéticos salen SOLO de las sesiones de train).
2. Genera N imágenes `syn_` (objetos pegados, móviles de otros colores, otras luces y webcams).
3. Crea `sinteticos_syn.zip` (images/ + labels/) y una muestra visual.

Ese zip se sube a Drive, a `YOLO-PROYECTO/datasets/`, junto a los de Roboflow. El notebook 02 lo
detecta y mete esas imágenes en train en vez de generar otras.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.datos import coco_zip_a_yolo, comprobar_fuga, publicos_fuera_de_train, recuento, repartir_por_sesion
from src.sintetico import PREFIJO, generar_sinteticos, leer_cajas

RAIZ = Path(__file__).resolve().parents[1]
NOMBRE_ZIP = "sinteticos_syn.zip"


def muestra(dataset: Path, nombres: dict, salida: Path, n: int = 12, semilla: int = 0) -> None:
    imgs = sorted((dataset / "train" / "images").glob(f"{PREFIJO}_*"))
    imgs = random.Random(semilla).sample(imgs, min(n, len(imgs)))
    color = {0: (255, 80, 0), 1: (0, 200, 255), 2: (0, 220, 0)}
    celdas = []
    for img in imgs:
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        for c, x1, y1, x2, y2 in leer_cajas(dataset / "train" / "labels" / (img.stem + ".txt"), w, h):
            cv2.rectangle(im, (x1, y1), (x2, y2), color.get(c, (255, 255, 255)), 3)
            cv2.putText(im, nombres[c], (x1, max(22, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color.get(c, (255, 255, 255)), 2)
        celdas.append(cv2.resize(im, (480, 270)))
    while len(celdas) % 4:
        celdas.append(np.zeros_like(celdas[0]))
    cv2.imwrite(str(salida), np.vstack([np.hstack(celdas[i:i + 4]) for i in range(0, len(celdas), 4)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", required=True, help="carpeta con los zips exportados de Roboflow")
    ap.add_argument("--patron", default="Detector-Examenes-YOLO*.zip",
                    help="qué zips de la carpeta son exports de Roboflow (los demás se ignoran)")
    ap.add_argument("--n", type=int, default=500, help="número de imágenes sintéticas")
    ap.add_argument("--trabajo", default=str(RAIZ / "data" / "dataset_local"), help="carpeta temporal del dataset")
    ap.add_argument("--salida", default=str(RAIZ.parent / NOMBRE_ZIP))
    ap.add_argument("--prob-color", type=float, default=0.8, help="prob. de cambiar el color de cada objeto")
    ap.add_argument("--clases-color", default="movil,auriculares", help="clases a las que se cambia el color")
    ap.add_argument("--peso-movil", type=float, default=2.0)
    ap.add_argument("--peso-papel", type=float, default=2.0)
    ap.add_argument("--peso-auriculares", type=float, default=0.5)
    ap.add_argument("--semilla", type=int, default=42)
    a = ap.parse_args()

    nombres = {int(k): v for k, v in yaml.safe_load((RAIZ / "configs" / "data.yaml").read_text(encoding="utf-8"))["names"].items()}
    particiones = yaml.safe_load((RAIZ / "configs" / "particiones.yaml").read_text(encoding="utf-8"))
    def es_export(z: Path) -> bool:
        try:
            with zipfile.ZipFile(z) as zz:
                n = zz.namelist()
            return any(x.endswith(".json") and "annotations" in x for x in n) or any(x.endswith("data.yaml") for x in n)
        except zipfile.BadZipFile:
            return False

    zips = sorted(z for z in Path(a.zips).glob(a.patron) if not z.name.startswith("sinteticos") and es_export(z))
    if not zips:
        raise SystemExit(f"No hay zips de Roboflow en {a.zips}")

    trabajo = Path(a.trabajo)
    export = trabajo / "_export"
    if trabajo.exists():
        shutil.rmtree(trabajo)
    export.mkdir(parents=True)
    print("1) Zips de Roboflow")
    for z in zips:
        with zipfile.ZipFile(z) as zz:
            es_coco = any(n.endswith(".json") and "annotations" in n for n in zz.namelist())
        if es_coco:
            r = coco_zip_a_yolo(z, export, nombres)
            print(f"   {z.name}: sesión {r['sesion']}, {r['imagenes']} imágenes, {r['instancias']}"
                  + (f"  ⚠ descartadas {r['descartadas']}" if r["descartadas"] else "")
                  + (f"  · {r['duplicadas_quitadas']} cajas repetidas quitadas" if r.get("duplicadas_quitadas") else ""))
        else:
            zipfile.ZipFile(z).extractall(export / z.stem)
            print(f"   {z.name}: export YOLO descomprimido")

    dataset = trabajo / "dataset"
    res = repartir_por_sesion(export, dataset, particiones)
    print("2) Reparto por sesión:", res["copiadas"], "(train:", particiones["train"], ")")

    print(f"3) Generando {a.n} sintéticas a partir de train...")
    r = generar_sinteticos(dataset, nombres, n=a.n, semilla=a.semilla, prob_color=a.prob_color,
                           clases_color=tuple(c.strip() for c in a.clases_color.split(",") if c.strip()),
                           peso_clase={"movil": a.peso_movil, "papel": a.peso_papel, "auriculares": a.peso_auriculares})
    for k in ("origenes", "recortes_por_clase", "objetos_pegados", "recoloreados", "condiciones", "sin_hueco"):
        print(f"   {k}: {r[k]}")
    assert not comprobar_fuga(dataset) and not publicos_fuera_de_train(dataset), "fuga de datos"

    tabla = [f for f in recuento(dataset, nombres) if f["sesion"] == PREFIJO]
    salida = Path(a.salida)
    with zipfile.ZipFile(salida, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("images", "labels"):
            for p in sorted((dataset / "train" / sub).glob(f"{PREFIJO}_*")):
                z.write(p, f"{sub}/{p.name}")
        z.writestr("informe.json", json.dumps({**r, "recuento": tabla, "particiones": particiones,
                                               "zips_origen": [x.name for x in zips]}, indent=2, ensure_ascii=False))
    vista = salida.with_name("muestra_sinteticos.jpg")
    muestra(dataset, nombres, vista)
    print(f"4) Listo: {salida} ({salida.stat().st_size / 1e6:.1f} MB) · muestra: {vista}")
    print("   Instancias en las sintéticas:", {k: v for k, v in (tabla[0] if tabla else {}).items() if k in nombres.values()})
    print(f"   Súbelo a Drive: YOLO-PROYECTO/datasets/{NOMBRE_ZIP}")


if __name__ == "__main__":
    main()
