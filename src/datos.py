"""Preparación de datos: extraer fotogramas, repartir lo propio POR SESIÓN y añadir
datasets públicos SOLO a train (validación y test son siempre sesiones propias)."""
from __future__ import annotations

import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

EXT_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PATRON_SESION = re.compile(r"^(s\d{2})_")          # sesiones propias: s01_, s02_...
PATRON_FUENTE = re.compile(r"^(s\d{2}|pub\d+|syn)_")   # + públicos (pub1_...) y sintéticos (syn_)


def _huella(frame: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)


def extraer_fotogramas(video: str | Path, destino: str | Path, sesion: str, fps_objetivo: float = 2.0,
                       umbral_duplicado: float = 4.0, ancho_max: int = 1280) -> dict:
    """Guarda fotogramas `<sesion>_<frame>.jpg` a `fps_objetivo`, saltando casi-duplicados.

    umbral_duplicado: diferencia media de gris (0-255) con el último guardado por debajo
    de la cual el fotograma se considera repetido (escena quieta).
    """
    if not PATRON_SESION.match(f"{sesion}_"):
        raise ValueError("La sesión debe ser 's' + 2 dígitos, p. ej. 's03'")
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    paso = max(1, round(fps / fps_objetivo))
    idx = guardados = duplicados = 0
    ultima = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % paso == 0:
            if frame.shape[1] > ancho_max:
                esc = ancho_max / frame.shape[1]
                frame = cv2.resize(frame, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
            h = _huella(frame)
            if ultima is not None and float(np.abs(h - ultima).mean()) < umbral_duplicado:
                duplicados += 1
            else:
                cv2.imwrite(str(destino / f"{sesion}_{idx:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                ultima = h
                guardados += 1
        idx += 1
    cap.release()
    return {"video": Path(video).name, "sesion": sesion, "fps_video": round(fps, 2), "fotogramas_video": idx,
            "guardados": guardados, "duplicados_descartados": duplicados}


def sesion_de(nombre: str) -> str | None:
    """Roboflow renombra a 's03_000420_jpg.rf.<hash>.jpg': el prefijo de sesión se conserva."""
    m = PATRON_FUENTE.match(Path(nombre).name)
    return m.group(1) if m else None


def repartir_por_sesion(export_roboflow: str | Path, destino: str | Path, particiones: dict[str, list[str]]) -> dict:
    """Reúne TODAS las imágenes del export (da igual cómo las repartiera Roboflow) y las
    recoloca en train/val/test según su sesión. Así es imposible la fuga entre particiones.
    Las imágenes sin .txt se copian igualmente con un .txt vacío (negativos)."""
    export_roboflow, destino = Path(export_roboflow), Path(destino)
    sesion_a_part = {s: p for p, ss in particiones.items() for s in ss}
    repetidas = [s for s, n in Counter(s for ss in particiones.values() for s in ss).items() if n > 1]
    if repetidas:
        raise ValueError(f"Sesiones en más de una partición: {repetidas}")
    if destino.exists():
        shutil.rmtree(destino)
    for p in particiones:
        (destino / p / "images").mkdir(parents=True)
        (destino / p / "labels").mkdir(parents=True)

    sin_sesion, sin_particion = [], []
    copiadas = Counter()
    for img in export_roboflow.rglob("*"):
        if img.suffix.lower() not in EXT_IMG or "images" not in img.parts:
            continue
        s = sesion_de(img.name)
        if s is None or s.startswith(("pub", "syn")):
            sin_sesion.append(img.name)
            continue
        part = sesion_a_part.get(s)
        if part is None:
            sin_particion.append(img.name)
            continue
        etiqueta = img.parent.parent / "labels" / (img.stem + ".txt")
        shutil.copy2(img, destino / part / "images" / img.name)
        txt_dest = destino / part / "labels" / (img.stem + ".txt")
        if etiqueta.exists():
            shutil.copy2(etiqueta, txt_dest)
        else:
            txt_dest.write_text("")
        copiadas[part] += 1
    return {"copiadas": dict(copiadas), "sin_sesion": sin_sesion, "sesion_sin_particion": sin_particion}


def recuento(dataset: str | Path, nombres: dict[int, str]) -> list[dict]:
    """Tabla para DATASET.md: imágenes, negativos e instancias por clase, por partición y sesión."""
    filas = []
    for part_dir in sorted(Path(dataset).iterdir()):
        if not (part_dir / "labels").exists():
            continue
        por_sesion: dict[str, Counter] = defaultdict(Counter)
        for txt in (part_dir / "labels").glob("*.txt"):
            s = sesion_de(txt.name) or "?"
            lineas = [l for l in txt.read_text().splitlines() if l.strip()]
            c = por_sesion[s]
            c["imagenes"] += 1
            c["negativos"] += int(not lineas)
            for l in lineas:
                c[nombres.get(int(l.split()[0]), "?")] += 1
        for s, c in sorted(por_sesion.items()):
            filas.append({"particion": part_dir.name, "sesion": s, "imagenes": c["imagenes"],
                          "negativos": c["negativos"], **{n: c[n] for n in nombres.values()}})
    return filas


def comprobar_fuga(dataset: str | Path) -> dict[str, set[str]]:
    """Devuelve {sesion: {particiones}} solo para sesiones que aparecen en más de una."""
    vistas: dict[str, set[str]] = defaultdict(set)
    for part_dir in Path(dataset).iterdir():
        for img in (part_dir / "images").glob("*") if (part_dir / "images").exists() else []:
            vistas[sesion_de(img.name) or "?"].add(part_dir.name)
    return {s: p for s, p in vistas.items() if len(p) > 1}


# ----------------------------------------------------------------------------- públicos
def _nombres_export(export: Path) -> dict[int, str]:
    """Lee las clases del data.yaml que incluye un export YOLO de Roboflow."""
    import yaml
    cand = list(export.rglob("data.yaml"))
    if not cand:
        raise FileNotFoundError(f"No hay data.yaml en {export}")
    names = yaml.safe_load(cand[0].read_text(encoding="utf-8"))["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}


def importar_publico(export: str | Path, dataset: str | Path, prefijo: str, mapa: dict[str, str | None],
                     nombres_destino: dict[int, str], max_imagenes: int | None = None, semilla: int = 0) -> dict:
    """Copia un dataset público (export YOLO de Roboflow) a dataset/train con el prefijo
    `prefijo_` y las clases traducidas a las nuestras con `mapa` (clase origen -> destino,
    None = descartar; sin distinguir mayúsculas). Las clases que no estén en `mapa` se
    descartan y se informan. Todas sus imágenes van a TRAIN, nunca a val/test.
    """
    import random
    export, dataset = Path(export), Path(dataset)
    if not re.fullmatch(r"pub\d+", prefijo):
        raise ValueError("El prefijo debe ser 'pub' + número, p. ej. 'pub1'")
    origen = _nombres_export(export)
    mapa_l = {k.lower(): v for k, v in mapa.items()}
    id_destino = {v: k for k, v in nombres_destino.items()}
    traduccion, sin_mapa = {}, []
    for i, n in origen.items():
        if n.lower() in mapa_l:
            d = mapa_l[n.lower()]
            if d is not None:
                traduccion[i] = id_destino[d]
        else:
            sin_mapa.append(n)
    (dataset / "train" / "images").mkdir(parents=True, exist_ok=True)
    (dataset / "train" / "labels").mkdir(parents=True, exist_ok=True)
    imagenes = sorted(p for p in export.rglob("*") if p.suffix.lower() in EXT_IMG and "images" in p.parts)
    if max_imagenes and len(imagenes) > max_imagenes:
        random.Random(semilla).shuffle(imagenes)
        imagenes = sorted(imagenes[:max_imagenes])
    instancias, descartadas, n = Counter(), Counter(), 0
    for img in imagenes:
        txt = img.parent.parent / "labels" / (img.stem + ".txt")
        lineas = []
        for l in (txt.read_text().splitlines() if txt.exists() else []):
            partes = l.split()
            if len(partes) < 5:
                continue
            c = int(partes[0])
            if c in traduccion:
                lineas.append(" ".join([str(traduccion[c])] + partes[1:5]))
                instancias[nombres_destino[traduccion[c]]] += 1
            else:
                descartadas[origen.get(c, str(c))] += 1
        nombre = f"{prefijo}_{img.name}"
        shutil.copy2(img, dataset / "train" / "images" / nombre)
        (dataset / "train" / "labels" / (Path(nombre).stem + ".txt")).write_text("\n".join(lineas))
        n += 1
    return {"imagenes": n, "instancias": dict(instancias), "clases_origen": origen,
            "descartadas": dict(descartadas), "clases_sin_mapa": sin_mapa}


def escribir_listas(dataset: str | Path) -> dict[str, Path]:
    """Listas de train para cada experimento, sin duplicar imágenes:
    - train_propios.txt: solo sesiones propias (s01_, s02_...)
    - train_sinteticos.txt: propias + sintéticas (syn_)
    - train_todo.txt: todo lo que haya en train (propias + públicas + sintéticas)"""
    dataset = Path(dataset)
    imgs = sorted((dataset / "train" / "images").glob("*"))
    fuente = {p: (sesion_de(p.name) or "") for p in imgs}
    listas = {
        "propios": [p for p in imgs if PATRON_SESION.match(p.name)],
        "sinteticos": [p for p in imgs if PATRON_SESION.match(p.name) or fuente[p] == "syn"],
        "todo": imgs,
    }
    rutas = {}
    for nombre, lista in listas.items():
        rutas[nombre] = dataset / f"train_{nombre}.txt"
        rutas[nombre].write_text("\n".join(str(p.resolve()) for p in lista))
    return rutas


def publicos_fuera_de_train(dataset: str | Path) -> list[str]:
    """Imágenes públicas o sintéticas que hayan acabado en val o test (debe estar vacía)."""
    malas = []
    for part in ("val", "test"):
        d = Path(dataset) / part / "images"
        if d.exists():
            malas += [f"{part}/{p.name}" for p in d.glob("*") if (sesion_de(p.name) or "").startswith(("pub", "syn"))]
    return malas


# ----------------------------------------------------------------------------- COCO (Roboflow)
def _normaliza(nombre: str) -> str:
    import unicodedata
    n = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode().lower().strip()
    return n.replace("-", " ").replace("_", " ")


# Nombres alternativos que se han usado al etiquetar -> clase del proyecto
ALIAS_CLASES = {
    "papel_examen": "papel", "papel examen": "papel", "hoja": "papel", "chuleta": "papel", "paper": "papel",
    "telefono": "movil", "phone": "movil", "cell phone": "movil", "mobile phone": "movil", "movil_examen": "movil",
    "cascos": "auriculares", "airpods": "auriculares", "headphones": "auriculares", "earphones": "auriculares",
    "earbuds": "auriculares",
}


def quitar_duplicadas(cajas: list[tuple[int, float, float, float, float]], iou_max: float = 0.5,
                      contenida_max: float = 0.85) -> tuple[list, int]:
    """Limpia cajas repetidas de la MISMA clase en una imagen (el auto-etiquetado de Roboflow
    pone a veces 2–3 cajas en el mismo móvil, o una caja pequeña dentro de la del objeto).

    cajas: [(clase, x, y, ancho, alto)]. Dos cajas son la misma si su IoU > iou_max o si
    la pequeña está dentro de la grande en más de `contenida_max`. Se queda la más grande.
    Devuelve (cajas_limpias, cuántas se han quitado)."""
    orden = sorted(cajas, key=lambda c: c[3] * c[4], reverse=True)
    quedan = []
    for c in orden:
        repetida = False
        for q in quedan:
            if q[0] != c[0]:
                continue
            ix = max(0.0, min(c[1] + c[3], q[1] + q[3]) - max(c[1], q[1]))
            iy = max(0.0, min(c[2] + c[4], q[2] + q[4]) - max(c[2], q[2]))
            inter = ix * iy
            union = c[3] * c[4] + q[3] * q[4] - inter
            if (union and inter / union > iou_max) or inter / max(1e-6, c[3] * c[4]) > contenida_max:
                repetida = True
                break
        if not repetida:
            quedan.append(c)
    return quedan, len(cajas) - len(quedan)


def coco_zip_a_yolo(zip_coco: str | Path, destino: str | Path, nombres_destino: dict[int, str],
                    alias: dict[str, str] | None = None, limpiar: bool = True) -> dict:
    """Convierte un export COCO de Roboflow (.zip con `_annotations.coco.json` en cada
    carpeta train/valid/test) a la estructura YOLO que usa el resto del proyecto:

        destino/<nombre_del_zip>/images/*.jpg   y   destino/<nombre_del_zip>/labels/*.txt

    - Las clases se emparejan POR NOMBRE con `nombres_destino` (sin tildes ni mayúsculas).
      `ALIAS_CLASES` traduce nombres alternativos (p. ej. `papel_examen` -> `papel`) y `alias`
      permite añadir más. Las que no casan se descartan y se informan.
    - Las imágenes sin anotaciones quedan con .txt vacío (negativos).
    - `limpiar`: quita cajas repetidas de la misma clase sobre el mismo objeto
      (`quitar_duplicadas`); el número sale en `duplicadas_quitadas`.
    - Si el nombre de la imagen no empieza por la sesión (s01_...), se le pone el prefijo
      sacado del nombre del zip ("...-S01 - ..." -> s01_) para poder repartir por sesión.
    """
    import json
    import tempfile
    import zipfile

    zip_coco, destino = Path(zip_coco), Path(destino)
    m = re.search(r"[sS](\d{2})(?!\d)", zip_coco.stem)
    sesion_zip = f"s{m.group(1)}" if m else None
    id_destino = {_normaliza(v): k for k, v in nombres_destino.items()}
    for a, b in {**ALIAS_CLASES, **(alias or {})}.items():
        if _normaliza(b) in id_destino:
            id_destino.setdefault(_normaliza(a), id_destino[_normaliza(b)])
    salida = destino / re.sub(r"[^\w.-]+", "_", zip_coco.stem)
    if salida.exists():
        shutil.rmtree(salida)
    (salida / "images").mkdir(parents=True)
    (salida / "labels").mkdir(parents=True)

    instancias, descartadas, sin_sesion = Counter(), Counter(), 0
    duplicadas, imgs_con_dup = 0, []
    n_img = 0
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_coco) as z:
            z.extractall(tmp)
        jsons = list(Path(tmp).rglob("*annotations*.json"))
        if not jsons:
            raise FileNotFoundError(f"{zip_coco.name} no contiene _annotations.coco.json (¿export en otro formato?)")
        categorias_vistas = {}
        for js in jsons:
            coco = json.loads(js.read_text(encoding="utf-8"))
            cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
            categorias_vistas.update(cats)
            por_imagen = defaultdict(list)
            for a in coco.get("annotations", []):
                por_imagen[a["image_id"]].append(a)
            for im in coco.get("images", []):
                origen = js.parent / im["file_name"]
                if not origen.exists():
                    continue
                nombre = Path(im["file_name"]).name
                if not PATRON_SESION.match(nombre):
                    if sesion_zip is None:
                        sin_sesion += 1
                    else:
                        nombre = f"{sesion_zip}_{nombre}"
                w, h = float(im["width"]), float(im["height"])
                cajas_img = []
                for a in por_imagen.get(im["id"], []):
                    cat = cats.get(a["category_id"], "?")
                    cid = id_destino.get(_normaliza(cat))
                    if cid is None:
                        descartadas[cat] += 1
                        continue
                    x, y, bw, bh = a["bbox"]
                    if bw <= 0 or bh <= 0:
                        continue
                    cajas_img.append((cid, float(x), float(y), float(bw), float(bh)))
                if limpiar:
                    cajas_img, quitadas = quitar_duplicadas(cajas_img)
                    duplicadas += quitadas
                    if quitadas:
                        imgs_con_dup.append(nombre)
                lineas = []
                for cid, x, y, bw, bh in cajas_img:
                    lineas.append(f"{cid} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
                    instancias[nombres_destino[cid]] += 1
                shutil.copy2(origen, salida / "images" / nombre)
                (salida / "labels" / (Path(nombre).stem + ".txt")).write_text("\n".join(lineas))
                n_img += 1
    return {"zip": zip_coco.name, "sesion": sesion_zip, "imagenes": n_img, "instancias": dict(instancias),
            "negativos": sum(1 for t in (salida / "labels").glob("*.txt") if not t.read_text().strip()),
            "descartadas": dict(descartadas), "sin_sesion": sin_sesion,
            "duplicadas_quitadas": duplicadas, "imagenes_con_duplicadas": imgs_con_dup,
            "categorias_zip": sorted(set(categorias_vistas.values())), "carpeta": str(salida)}
