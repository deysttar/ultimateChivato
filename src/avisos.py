"""Lógica de avisos: convierte detecciones sueltas por fotograma en incidencias con duración.

Regla (configs/avisos.yaml):
  * Una RACHA es una secuencia de fotogramas con una detección del mismo tipo
    (movil, auriculares, papel, mirada, ausente, hablar) con conf >= conf_bajo. Huecos menores que
    `hueco_segundos` no cortan la racha (el detector "parpadea").
  * Al cerrarse la racha:
      - AVISO   si acumula >= min_segundos[tipo] con conf >= conf_alto.
      - DUDOSO  si no llega, pero la racha completa dura >= min_segundos[tipo].
      - Si no, se descarta (gesto breve: mirar la hora, rascarse...).

Las duraciones se miden con el TIEMPO REAL de cada fotograma, así que funciona igual
con un vídeo grabado que con la webcam en directo (donde los FPS varían).
Con min_segundos = 0 se obtiene el sistema "sin regla temporal", para comparar.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Deteccion:
    tipo: str                 # movil | mirada | ausente
    conf: float
    caja: tuple[float, float, float, float] | None = None


@dataclass
class Aviso:
    tipo: str
    nivel: str                # aviso | dudoso
    inicio_s: float
    fin_s: float
    duracion_s: float
    conf_media: float
    conf_max: float
    n_fotogramas: int

    def a_dict(self) -> dict:
        d = asdict(self)
        for k in ("inicio_s", "fin_s", "duracion_s"):
            d[k] = round(d[k], 2)
        for k in ("conf_media", "conf_max"):
            d[k] = round(d[k], 3)
        return d


@dataclass
class _Racha:
    inicio_s: float
    ultimo_s: float
    confs: list[float] = field(default_factory=list)
    t_alto: float = 0.0       # segundos acumulados con conf >= conf_alto


class MotorAvisos:
    def __init__(self, conf_bajo: float = 0.25, conf_alto: float = 0.50,
                 min_segundos: dict[str, float] | float = 1.5, hueco_segundos: float = 0.5,
                 dt_inicial: float = 0.1):
        self.conf_bajo = conf_bajo
        self.conf_alto = conf_alto
        self.min_segundos = min_segundos
        self.hueco = hueco_segundos
        self._dt_medio = dt_inicial
        self._t_prev: float | None = None
        self._rachas: dict[str, _Racha] = {}
        self.avisos: list[Aviso] = []

    @classmethod
    def desde_config(cls, cfg: dict, sin_regla_temporal: bool = False) -> "MotorAvisos":
        return cls(conf_bajo=cfg["conf_bajo"], conf_alto=cfg["conf_alto"],
                   min_segundos=0.0 if sin_regla_temporal else cfg["min_segundos"],
                   hueco_segundos=cfg["hueco_segundos"])

    def _min(self, tipo: str) -> float:
        if isinstance(self.min_segundos, dict):
            return self.min_segundos.get(tipo, 1.5)
        return self.min_segundos

    def actualizar(self, t: float, detecciones: list[Deteccion]) -> None:
        """Procesa un fotograma en el instante t (segundos desde el inicio)."""
        dt = self._dt_medio if self._t_prev is None else min(max(t - self._t_prev, 0.0), self.hueco)
        if self._t_prev is not None and dt > 0:
            self._dt_medio = 0.9 * self._dt_medio + 0.1 * dt
        self._t_prev = t

        mejor: dict[str, float] = {}
        for d in detecciones:
            if d.conf >= self.conf_bajo:
                mejor[d.tipo] = max(mejor.get(d.tipo, 0.0), d.conf)

        for tipo, conf in mejor.items():
            r = self._rachas.get(tipo)
            if r is None:
                r = self._rachas[tipo] = _Racha(inicio_s=t, ultimo_s=t)
            r.ultimo_s = t
            r.confs.append(conf)
            if conf >= self.conf_alto:
                r.t_alto += dt

        for tipo in [k for k, r in self._rachas.items() if k not in mejor and t - r.ultimo_s > self.hueco]:
            self._cerrar(tipo)

    def _cerrar(self, tipo: str) -> None:
        r = self._rachas.pop(tipo)
        minimo = self._min(tipo)
        dur_total = r.ultimo_s - r.inicio_s + self._dt_medio
        if r.t_alto > 0 and r.t_alto >= minimo:
            nivel = "aviso"
        elif minimo == 0 or dur_total >= minimo:
            nivel = "dudoso"
        else:
            return
        self.avisos.append(Aviso(tipo, nivel, r.inicio_s, r.ultimo_s + self._dt_medio, dur_total,
                                 sum(r.confs) / len(r.confs), max(r.confs), len(r.confs)))

    def activos(self) -> set[str]:
        """Tipos cuya racha actual YA cumple la condición de aviso (para avisar en directo)."""
        return {k for k, r in self._rachas.items() if r.t_alto > 0 and r.t_alto >= self._min(k)}

    def cerrar_todo(self) -> list[Aviso]:
        for tipo in list(self._rachas):
            self._cerrar(tipo)
        self.avisos.sort(key=lambda a: a.inicio_s)
        return self.avisos
