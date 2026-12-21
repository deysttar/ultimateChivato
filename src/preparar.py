"""Prepara el dataset YOLO completo a partir de los zips de Drive, en un solo paso.

Lo usan los notebooks 03 y 04 cuando el dataset no está (p. ej. en Colab, que borra
/content al reiniciar). Hace lo mismo que el notebook 02, sin las explicaciones:

1. Convierte los zips de Roboflow (COCO o YOLOv11) quitando cajas repetidas.
2. Reparte por sesión según configs/particiones.yaml (sin fuga entre particiones).
3. Mete en train las sintéticas de `sinteticos_syn.zip`, si existe.
4. Comprueba la fuga y escribe configs/data.yaml, data_propios.yaml y data_sinteticos.yaml.

El dataset debe ir en disco local (en Colab `/content/dataset`): leer miles de imágenes
desde Drive es muy lento y, si se corta, quedan carpetas a medias.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import yaml

from src.datos import (coco_zip_a_yolo, comprobar_fuga, escribir_listas, publicos_fuera_de_train,
                       repartir_por_sesion)
from src.sintetico import PREFIJO

NOMBRE_SINTETICOS = "sinteticos_syn.zip"


def _es_export(z: Path) -> bool:
    try:
        with zipfile.ZipFile(z) as zz:
            n = zz.namelist()
        return any(x.endswith(".json") and "annotations" in x for x in n) or any(x.endswith("data.yaml") for x in n)
    except zipfile.BadZipFile:
        return False


def nombres_clases(raiz: str | Path) -> dict[int, str]:
    d = yaml.safe_load((Path(raiz) / "configs" / "data.yaml").read_text(encoding="utf-8"))
    return {int(k): v for k, v in d["names"].items()}


def escribir_yamls(dataset: str | Path, raiz: str | Path, nombres: dict[int, str]) -> dict[str, int]:
    """configs/data*.yaml apuntando a `dataset`. Devuelve imágenes de train de cada uno."""
    dataset, raiz = Path(dataset), Path(raiz)
    listas = escribir_listas(dataset)
    cuentas = {}
    for nombre, lista in [("data.yaml", listas["todo"]), ("data_propios.yaml", listas["propios"]),
                          ("data_sinteticos.yaml", listas["sinteticos"])]:
        y = {"path": str(dataset), "train": str(lista), "val": "val/images", "test": "test/images", "names": nombres}
        (raiz / "configs" / nombre).write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False), encoding="utf-8")
        cuentas[nombre] = len([l for l in lista.read_text().splitlines() if l.strip()])
    return cuentas


def dataset_listo(dataset: str | Path, raiz: str | Path, particiones: dict | None = None) -> bool:
    """True si el dataset existe, cada partición con sesiones tiene imágenes y los yaml apuntan a él."""
    dataset, raiz = Path(dataset), Path(raiz)
    particiones = particiones or yaml.safe_load((raiz / "configs" / "particiones.yaml").read_text(encoding="utf-8"))
    for parte, sesiones in particiones.items():
        if sesiones and not any((dataset / parte / "images").glob("*")):
            return False
    for nombre in ("data.yaml", "data_propios.yaml", "data_sinteticos.yaml"):
        f = raiz / "configs" / nombre
        if not f.exists():
            return False
        y = yaml.safe_load(f.read_text(encoding="utf-8"))
        if Path(y.get("path", "")) != dataset or not Path(y.get("train", "")).exists():
            return False
    return True


def preparar_dataset(dir_zips: str | Path, raiz: str | Path, dataset: str | Path,
                     export: str | Path | None = None, sinteticos: bool = True) -> dict:
    dir_zips, raiz, dataset = Path(dir_zips), Path(raiz), Path(dataset)
    export = Path(export) if export else dataset.parent / (dataset.name + "_export")
    nombres = nombres_clases(raiz)
    particiones = yaml.safe_load((raiz / "configs" / "particiones.yaml").read_text(encoding="utf-8"))

    zips = sorted(z for z in dir_zips.glob("*.zip") if not z.name.startswith("sinteticos") and _es_export(z))
    if not zips:
        raise FileNotFoundError(f"No hay zips de Roboflow en {dir_zips}")
    if export.exists():
        shutil.rmtree(export)
    export.mkdir(parents=True)
    print("1) Zips de Roboflow")
    for z in zips:
        with zipfile.ZipFile(z) as zz:
            es_coco = any(n.endswith(".json") and "annotations" in n for n in zz.namelist())
        if es_coco:
            r = coco_zip_a_yolo(z, export, nombres)
            print(f"   {z.name}: {r['sesion']}, {r['imagenes']} imágenes, {r['instancias']}"
                  + (f" · {r['duplicadas_quitadas']} cajas repetidas quitadas" if r.get("duplicadas_quitadas") else "")
                  + (f" · ⚠ descartadas {r['descartadas']}" if r["descartadas"] else ""))
        else:
            zipfile.ZipFile(z).extractall(export / z.stem)
            print(f"   {z.name}: export YOLO")

    res = repartir_por_sesion(export, dataset, particiones)
    shutil.rmtree(export, ignore_errors=True)
    print("2) Reparto por sesión:", res["copiadas"], "·", particiones)
    if res["sesion_sin_particion"]:
        print("   ⚠ sesiones sin partición (no se usan):", sorted({n[:3] for n in res["sesion_sin_particion"]}))

    zsyn = dir_zips / NOMBRE_SINTETICOS
    n_syn = 0
    if sinteticos and zsyn.exists():
        with zipfile.ZipFile(zsyn) as z:
            for n in z.namelist():
                if n.startswith(("images/", "labels/")) and Path(n).name.startswith(PREFIJO):
                    (dataset / "train" / n).write_bytes(z.read(n))
                    n_syn += n.startswith("images/")
        print(f"3) Sintéticas de {zsyn.name}: {n_syn} imágenes en train")
    else:
        print("3) Sin sintéticas" + ("" if sinteticos else " (desactivadas)") + f" (no hay {zsyn.name})" * (sinteticos and not zsyn.exists()))

    fuga = comprobar_fuga(dataset)
    assert not fuga, f"FUGA DE DATOS: {fuga}"
    mal = publicos_fuera_de_train(dataset)
    assert not mal, f"Públicas o sintéticas fuera de train: {mal[:5]}"
    cuentas = escribir_yamls(dataset, raiz, nombres)
    print("4) ✓ sin fuga ·", {k: f"{v} imágenes de train" for k, v in cuentas.items()})
    return {"copiadas": res["copiadas"], "sinteticas": n_syn, "yamls": cuentas}
