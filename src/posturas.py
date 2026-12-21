"""Incidencias de un fotograma del examen a partir de los objetos detectados y de la pose.

Objetos (modelo entrenado):  movil · auriculares · papel
Pose (YOLO-pose, sin etiquetar nada):
  * ausente   no hay nadie delante de la webcam
  * mirada    cabeza girada: no mira a la pantalla del examen
  * hablar    la boca se mueve de forma sostenida (src/boca.py, sin audio)

La persona examinada es la más grande en la imagen (la más cercana a la webcam). Las
personas de fondo no se analizan. Nunca se identifica a nadie: solo posiciones de puntos.
"""
from __future__ import annotations

from src.avisos import Deteccion
from src.detector import TIPOS_OBJETO, Persona, giro_cabeza, movil_en_uso
from src.privacidad import caja_cabeza


def persona_principal(personas: list[Persona], conf_min: float = 0.5) -> Persona | None:
    validas = [p for p in personas if p.conf >= conf_min]
    return max(validas, key=lambda p: p.area) if validas else None


def detecciones_frame(objetos, personas: list[Persona] | None, cfg: dict, habla=None):
    """Combina objetos, pose y boca de un fotograma.

    objetos: [(tipo, conf, caja)] del detector. personas: None si la pose está desactivada.
    habla: salida de EstimadorHabla.actualizar() (None si no se pudo medir).
    Devuelve (detecciones para el motor, anotaciones [(caja, texto, tipo)],
              objetos_vistos [(tipo, conf, caja, cuenta)]).
    """
    dets, anot, vistos = [], [], []
    p = persona_principal(personas, cfg.get("persona_conf", 0.5)) if personas is not None else None

    for tipo, conf, caja in objetos:
        if tipo not in TIPOS_OBJETO:
            continue
        cuenta = True
        # Opcional: el móvil solo cuenta si está en la mano o junto a la cara.
        if tipo == "movil" and cfg.get("movil_requiere_mano", False) and personas is not None:
            uso = movil_en_uso(caja, p, cfg.get("movil_dist_rel", 0.6))
            cuenta = bool(uso) if uso is not None else False
        vistos.append((tipo, conf, caja, cuenta))
        if cuenta:
            dets.append(Deteccion(tipo, conf, caja))

    if personas is not None:
        if p is None:
            dets.append(Deteccion("ausente", 1.0))
        else:
            g = giro_cabeza(p)
            if g and g[0] >= cfg.get("mirada_umbral", 0.35):
                dets.append(Deteccion("mirada", g[1]))
                anot.append((caja_cabeza(p.kxy, p.kconf, p.caja), f"giro {g[0]:.2f}", "mirada"))
    if habla is not None:
        habla_si, actividad, caja_boca = habla
        if habla_si:
            # confianza en [0.5, 1]: más actividad sobre el umbral -> más segura
            umbral = cfg.get("habla_umbral", 6.0)
            conf = min(1.0, 0.5 + 0.5 * (actividad - umbral) / max(umbral, 1e-6))
            dets.append(Deteccion("hablar", conf))
            anot.append((caja_boca, f"boca {actividad:.1f}", "hablar"))
    return dets, anot, vistos
