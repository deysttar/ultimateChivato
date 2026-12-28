"""Hello World con YOLO: las mismas imágenes con dos umbrales de confianza.

    python docs/hello_world/hello_world.py        (desde la carpeta del proyecto)

Hace lo mismo que notebooks/00_hello_world.ipynb con las imágenes de entrada/ y guarda aquí
las imágenes con cajas (conf_0.25/ y conf_0.50/), detecciones.csv, detecciones.json y
resumen.csv, que incluye también las imágenes sin detecciones.
"""
import csv
import json
import time
from pathlib import Path

from ultralytics import YOLO

AQUI = Path(__file__).resolve().parent
UMBRALES = (0.25, 0.50)
PROCEDENCIA = {   # archivo -> (procedencia, escena)
    "bus.jpg": ("Imagen de ejemplo incluida en Ultralytics", "sencilla, sin relación con el proyecto"),
    "movil_claro.jpg": ("Propia: sesión s03, fotograma 12435", "sencilla"),
    "movil_tapado.jpg": ("Propia: sesión s03, fotograma 10320", "difícil: móvil tapado por la mano"),
    "sin_movil.jpg": ("Propia: sesión s03, fotograma 33000", "sin móvil"),
}


def escribir_csv(ruta, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


def main():
    modelo = YOLO(str(AQUI.parents[1] / "weights" / "yolo11n.pt"))   # COCO, 80 clases, sin ajustar
    imagenes = sorted((AQUI / "entrada").glob("*.jpg"))
    modelo.predict(str(imagenes[0]), verbose=False, device="cpu")    # calentamiento
    filas, resumen, tiempos = [], [], []
    for umbral in UMBRALES:
        carpeta = AQUI / f"conf_{umbral:.2f}"
        carpeta.mkdir(exist_ok=True)
        for img in imagenes:
            t0 = time.perf_counter()
            r = modelo.predict(str(img), conf=umbral, verbose=False, device="cpu")[0]
            tiempos.append(time.perf_counter() - t0)
            r.save(filename=str(carpeta / img.name))
            nombres = [r.names[int(c)] for c in r.boxes.cls.tolist()]
            for caja, conf, clase in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), nombres):
                filas.append({"umbral": umbral, "imagen": img.name, "clase": clase, "confianza": round(conf, 4),
                              **{k: round(v, 1) for k, v in zip(("x1", "y1", "x2", "y2"), caja)}})
            proc, escena = PROCEDENCIA.get(img.name, ("?", "?"))
            resumen.append({"umbral": umbral, "imagen": img.name, "procedencia": proc, "escena": escena,
                            "cajas": len(nombres), "moviles": nombres.count("cell phone")})
    escribir_csv(AQUI / "detecciones.csv", filas)
    escribir_csv(AQUI / "resumen.csv", resumen)
    (AQUI / "detecciones.json").write_text(json.dumps(filas, indent=2, ensure_ascii=False), encoding="utf-8")
    for x in resumen:
        print(x["umbral"], x["imagen"], x["cajas"], "cajas,", x["moviles"], "móvil")
    print(f"Media: {1000 * sum(tiempos) / len(tiempos):.0f} ms por imagen en CPU")


if __name__ == "__main__":
    main()
