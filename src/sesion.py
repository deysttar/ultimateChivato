"""Resumen de un examen a partir de los avisos (lo que revisa el profesor)."""
from __future__ import annotations


def _union(intervalos: list[tuple[float, float]]) -> list[tuple[float, float]]:
    salida: list[list[float]] = []
    for a, b in sorted(intervalos):
        if salida and a <= salida[-1][1]:
            salida[-1][1] = max(salida[-1][1], b)
        else:
            salida.append([a, b])
    return [(a, b) for a, b in salida]


def resumen_sesion(avisos: list[dict], duracion_s: float) -> dict:
    """avisos: dicts con tipo, nivel, inicio_s, fin_s. Solo cuentan los de nivel "aviso".

    - minutos con incidencia = unión de los intervalos (móvil + hablar a la vez no cuenta doble)
    - % sin incidencias = 1 - minutos con incidencia / duración
    - dudosos se cuentan aparte: el profesor los revisa con menor prioridad
    """
    av = [a for a in avisos if a.get("nivel", "aviso") == "aviso"]
    union = _union([(max(0.0, a["inicio_s"]), min(duracion_s, a["fin_s"])) for a in av])
    con_incidencia = sum(b - a for a, b in union)
    por_tipo: dict[str, dict] = {}
    for a in av:
        d = por_tipo.setdefault(a["tipo"], {"veces": 0, "segundos": 0.0, "primera_s": a["inicio_s"]})
        d["veces"] += 1
        d["segundos"] += a["fin_s"] - a["inicio_s"]
        d["primera_s"] = min(d["primera_s"], a["inicio_s"])
    return {
        "duracion_min": round(duracion_s / 60, 2),
        "incidencias": len(av),
        "minutos_con_incidencia": round(con_incidencia / 60, 2),
        "pct_sin_incidencias": round(100 * (1 - con_incidencia / duracion_s), 1) if duracion_s > 0 else 0.0,
        "por_tipo": {k: {"veces": v["veces"], "segundos": round(v["segundos"], 1), "primera_s": round(v["primera_s"], 1)}
                     for k, v in sorted(por_tipo.items())},
        "dudosos": sum(1 for a in avisos if a.get("nivel") == "dudoso"),
    }
