"use strict";
/* Vigía · supervisión de exámenes por webcam.
   El navegador captura la cámara (o un vídeo), envía cada fotograma a /api/frame y pinta
   lo que devuelve el servidor: cajas, señales, incidencias e índice de riesgo. */

const $ = (s) => document.querySelector(s);
const ANCHO_ENVIO = 640;

const TIPOS = {
  movil:       { nombre: "Móvil",       aviso: "Ha mirado el teléfono",   icono: '<rect x="7" y="2.5" width="10" height="19" rx="2.5"/><path d="M11 18.5h2"/>' },
  papel:       { nombre: "Papel",       aviso: "Papel o chuleta",         icono: '<path d="M6.5 2.5h8l4 4v15h-12z"/><path d="M14.5 2.5v4h4M9 12h6M9 15.5h6"/>' },
  auriculares: { nombre: "Auriculares", aviso: "Lleva auriculares",       icono: '<path d="M4 15v-3a8 8 0 0 1 16 0v3"/><rect x="3" y="14" width="4.5" height="6.5" rx="1.6"/><rect x="16.5" y="14" width="4.5" height="6.5" rx="1.6"/>' },
  mirada:      { nombre: "Giro cabeza", aviso: "Giro sospechoso",         icono: '<path d="M2.5 12s3.5-6.5 9.5-6.5S21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="15" cy="12" r="2.6"/>' },
  hablar:      { nombre: "Habla",       aviso: "Parece hablar",           icono: '<path d="M4 5.5h16v10H10l-4.5 3.5v-3.5H4z"/><path d="M8.5 10.5h.01M12 10.5h.01M15.5 10.5h.01"/>' },
  ausente:     { nombre: "Presencia",   aviso: "Se ha ausentado",         icono: '<circle cx="12" cy="8" r="3.8"/><path d="M4.5 20c1.4-3.6 4.2-5.5 7.5-5.5s6.1 1.9 7.5 5.5"/>' },
};
const ESTADOS = { ok: "Normal", detectado: "Detectado", alerta: "Alerta" };
const AVISO_ICONO = '<path d="M12 3.5l9 16H3z"/><path d="M12 10v4M12 17h.01"/>';
const color = (t) => getComputedStyle(document.documentElement).getPropertyValue(`--c-${t}`).trim() || "#888";
const svg = (paths) => `<svg viewBox="0 0 24 24" aria-hidden="true">${paths}</svg>`;
const reloj = (s, horas = false) => {
  s = Math.max(0, Math.floor(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  const p = (n) => String(n).padStart(2, "0");
  return horas || h ? `${p(h)}:${p(m)}:${p(x)}` : `${p(m)}:${p(x)}`;
};
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const ui = {
  video: $("#video"), overlay: $("#overlay"), escenario: $("#escenario"), vacio: $("#vacio"), hud: $("#hud"),
  error: $("#error"), camara: $("#camara"), sens: $("#sensibilidad"), pose: $("#pose"),
  iniciar: $("#btn-iniciar"), detener: $("#btn-detener"), alumno: $("#alumno"), modelo: $("#modelo"),
};

const st = {
  activo: false, fuente: "camara", stream: null, t0: 0, t: 0,
  ultimo: null, enviado: null, incid: new Map(), filtro: "todas", riesgo: { pct: 0, nivel: "bajo", motivos: [] },
  inicio: null, resumen: null,
  o: localStorage.getItem("vg.pref.o") === "1",
};

/* ------------------------------------------------------------------ señales */
function pintarSenales(senales = {}) {
  const usarPose = ui.pose.checked;
  $("#senales").innerHTML = Object.entries(TIPOS).map(([t, d]) => {
    const off = !usarPose && ["mirada", "hablar", "ausente"].includes(t);
    let e = off ? "ok" : senales[t] || "ok";
    if (st.o && e === "detectado") e = "ok";
    return `<div class="signal ${e} ${off ? "off" : ""}" title="${esc(d.nombre)}">
      <div class="signal-icon">${svg(d.icono)}</div>
      <div class="signal-text"><div class="signal-name">${d.nombre}</div><div class="signal-state">${off ? "Desactivado" : ESTADOS[e]}</div></div>
    </div>`;
  }).join("");
}

/* ------------------------------------------------------------------ cámara / vídeo */
async function listarCamaras() {
  try {
    const dev = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    const actual = ui.camara.value;
    ui.camara.innerHTML = dev.map((d, i) => `<option value="${d.deviceId}">${esc(d.label || `Cámara ${i + 1}`)}</option>`).join("")
      || '<option value="">Cámara predeterminada</option>';
    if (actual) ui.camara.value = actual;
  } catch { /* sin permisos todavía */ }
}

function mostrarError(msg) {
  ui.error.textContent = msg;
  ui.error.hidden = !msg;
}

async function iniciarCamara() {
  mostrarError("");
  if (!navigator.mediaDevices?.getUserMedia) {
    return mostrarError("Este navegador no permite usar la cámara aquí. Abre la página en Chrome en http://localhost:8600.");
  }
  try {
    const id = ui.camara.value;
    st.stream = await navigator.mediaDevices.getUserMedia({
      video: { ...(id ? { deviceId: { exact: id } } : {}), width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
  } catch (e) {
    const msg = {
      NotAllowedError: "Permiso de cámara denegado. Pulsa el icono de la cámara en la barra de direcciones y permite el acceso.",
      NotFoundError: "No se ha encontrado ninguna cámara conectada.",
      NotReadableError: "La cámara está en uso por otra aplicación (Teams, Zoom, la app Cámara…). Ciérrala y vuelve a intentarlo.",
      OverconstrainedError: "La cámara elegida no está disponible. Elige otra en el desplegable.",
    }[e.name] || `No se pudo abrir la cámara (${e.name || e}).`;
    return mostrarError(msg);
  }
  ui.video.srcObject = st.stream;
  ui.escenario.classList.remove("no-mirror");
  st.fuente = "camara";
  await ui.video.play();
  listarCamaras();
  arrancar();
}

async function iniciarVideo(url, nombre) {
  mostrarError("");
  ui.video.srcObject = null;
  ui.video.src = url;
  ui.escenario.classList.add("no-mirror");
  st.fuente = "video";
  ui.video.onended = () => st.activo && finalizar();
  try {
    await ui.video.play();
  } catch (e) {
    return mostrarError(`No se pudo reproducir el vídeo (${e.message || e}).`);
  }
  $("#hud-fuente").textContent = `VÍDEO · ${nombre}`.toUpperCase().slice(0, 48);
  arrancar();
}

async function arrancar() {
  await fetch("/api/iniciar", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ conf: parseFloat(ui.sens.value), pose: ui.pose.checked }),
  });
  st.activo = true;
  st.t0 = performance.now();
  st.v0 = null;   // instante del vídeo en el que empieza el análisis (puede empezar a mitad)
  st.t = 0;
  st.inicio = new Date();
  st.incid.clear();
  st.ultimo = null;
  $("#capturas").querySelectorAll(".capture").forEach((n) => n.remove());
  $("#capturas-vacio").hidden = false;
  ui.vacio.hidden = true;
  ui.hud.hidden = false;
  if (st.fuente === "camara") $("#hud-fuente").textContent = "EN DIRECTO";
  ui.detener.hidden = false;
  [ui.sens, ui.pose, ui.camara, ui.modelo].forEach((x) => (x.disabled = true));
  estado("live", st.fuente === "camara" ? "Supervisando" : "Analizando vídeo");
  actualizarPanel({ riesgo: { pct: 0, nivel: "bajo", motivos: [] }, incidencias: [], dudosas: 0, pct_sin_incidencias: 100, fps: 0 });
  bucle();
}

function estado(clase, texto) {
  $("#estado").className = `status status-${clase}`;
  $("#estado-texto").textContent = texto;
}

/* ------------------------------------------------------------------ bucle de análisis */
const lienzo = document.createElement("canvas");
async function bucle() {
  while (st.activo) {
    const v = ui.video;
    if (!v.videoWidth || v.paused && st.fuente === "video") { await new Promise((r) => setTimeout(r, 50)); continue; }
    const k = ANCHO_ENVIO / v.videoWidth;
    lienzo.width = ANCHO_ENVIO;
    lienzo.height = Math.round(v.videoHeight * k);
    const ctx = lienzo.getContext("2d");
    ctx.drawImage(v, 0, 0, lienzo.width, lienzo.height);
    if (st.v0 === null) st.v0 = st.fuente === "video" ? v.currentTime : 0;
    const t = st.fuente === "video" ? Math.max(0, v.currentTime - st.v0) : (performance.now() - st.t0) / 1000;
    const copia = document.createElement("canvas");
    copia.width = lienzo.width; copia.height = lienzo.height;
    copia.getContext("2d").drawImage(lienzo, 0, 0);
    const blob = await new Promise((r) => lienzo.toBlob(r, "image/jpeg", 0.78));
    try {
      const res = await fetch("/api/frame", { method: "POST", body: blob, headers: { "X-T": t.toFixed(3) } });
      if (!res.ok) throw new Error(res.status);
      const d = await res.json();
      if (!st.activo) break;
      st.t = d.t;
      st.ultimo = d;
      for (const id of d.nuevas) capturar(id, copia, d);
      actualizarPanel(d);
    } catch (e) {
      estado("idle", "Sin conexión con el servidor");
      await new Promise((r) => setTimeout(r, 800));
    }
  }
}

/* ------------------------------------------------------------------ dibujo de cajas */
function areaVideo() {
  const W = ui.escenario.clientWidth, H = ui.escenario.clientHeight;
  const vw = ui.video.videoWidth || 16, vh = ui.video.videoHeight || 9;
  const s = Math.min(W / vw, H / vh);
  return { W, H, w: vw * s, h: vh * s, x: (W - vw * s) / 2, y: (H - vh * s) / 2 };
}

function dibujarCajas(ctx, cajas, ox, oy, w, h, espejo, escala = 1) {
  ctx.lineJoin = "round";
  ctx.font = `600 ${Math.round(12 * escala)}px Inter, "Segoe UI", sans-serif`;
  for (const c of cajas) {
    let [x1, y1, x2, y2] = c.caja;
    if (espejo) [x1, x2] = [1 - x2, 1 - x1];
    const X = ox + x1 * w, Y = oy + y1 * h, BW = (x2 - x1) * w, BH = (y2 - y1) * h;
    const col = c.cuenta ? color(c.tipo) : "#8a93a6";
    ctx.strokeStyle = col;
    ctx.lineWidth = (c.activo ? 3 : 2) * escala;
    ctx.setLineDash(c.activo ? [] : [6 * escala, 4 * escala]);
    const r = 6 * escala;
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(X, Y, BW, BH, r) : ctx.rect(X, Y, BW, BH);
    ctx.stroke();
    ctx.setLineDash([]);
    const texto = c.texto ? `${TIPOS[c.tipo]?.nombre || c.tipo}` : `${TIPOS[c.tipo]?.nombre || c.tipo} ${Math.round(c.conf * 100)}%`;
    const tw = ctx.measureText(texto).width + 12 * escala, th = 20 * escala;
    const ty = Y - th - 4 * escala < 0 ? Y + BH + 4 * escala : Y - th - 4 * escala;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(X, ty, tw, th, 5 * escala) : ctx.rect(X, ty, tw, th);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.fillText(texto, X + 6 * escala, ty + 14 * escala);
  }
}

function pintarOverlay() {
  const c = ui.overlay, a = areaVideo(), dpr = window.devicePixelRatio || 1;
  if (c.width !== Math.round(a.W * dpr) || c.height !== Math.round(a.H * dpr)) {
    c.width = Math.round(a.W * dpr); c.height = Math.round(a.H * dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, a.W, a.H);
  if (st.activo && st.ultimo) dibujarCajas(ctx, st.o ? st.ultimo.cajas.filter((k) => k.activo) : st.ultimo.cajas, a.x, a.y, a.w, a.h, st.fuente === "camara");
  if (st.activo) $("#reloj").textContent = reloj(st.fuente === "video" ? ui.video.currentTime - (st.v0 ?? ui.video.currentTime) : (performance.now() - st.t0) / 1000, true);
  requestAnimationFrame(pintarOverlay);
}

/* ------------------------------------------------------------------ capturas */
function capturar(id, frame, d) {
  const inc = d.incidencias.find((i) => i.id === id);
  if (!inc) return;
  const c = document.createElement("canvas");
  c.width = frame.width; c.height = frame.height;
  const ctx = c.getContext("2d");
  ctx.drawImage(frame, 0, 0);
  dibujarCajas(ctx, d.cajas.filter((k) => k.cuenta), 0, 0, c.width, c.height, false, c.width / 640);
  // franja inferior con el aviso y el instante
  const h = 30;
  ctx.fillStyle = "rgba(8,10,15,.78)";
  ctx.fillRect(0, c.height - h, c.width, h);
  ctx.fillStyle = color(inc.tipo);
  ctx.fillRect(0, c.height - h, 5, h);
  ctx.fillStyle = "#fff";
  ctx.font = '600 13px Inter, "Segoe UI", sans-serif';
  ctx.fillText(`⚠ ${inc.mensaje}`, 14, c.height - 10);
  ctx.font = '500 12px Consolas, monospace';
  const marca = `${(ui.alumno.value || "Alumno").slice(0, 28)} · ${reloj(inc.inicio_s, true)}`;
  ctx.fillText(marca, c.width - ctx.measureText(marca).width - 12, c.height - 10);
  st.incid.set(id, { ...inc, img: c.toDataURL("image/jpeg", 0.88) });
  toast(inc);
}

function toast(inc) {
  const n = document.createElement("div");
  n.className = "toast";
  n.style.setProperty("--c", color(inc.tipo));
  n.innerHTML = `<div class="toast-icon">${svg(TIPOS[inc.tipo].icono)}</div><div><b>${esc(inc.mensaje)}</b><span>Incidencia confirmada · ${reloj(inc.inicio_s, true)}</span></div>`;
  $("#avisos").appendChild(n);
  setTimeout(() => { n.classList.add("out"); setTimeout(() => n.remove(), 320); }, 4200);
}

function pintarCapturas(lista) {
  const cont = $("#capturas");
  for (const inc of lista) {
    const guardada = st.incid.get(inc.id);
    if (!guardada) continue;
    Object.assign(guardada, inc, { img: guardada.img });
    let card = cont.querySelector(`[data-id="${inc.id}"]`);
    if (!card) {
      card = document.createElement("div");
      card.className = "capture";
      card.dataset.id = inc.id;
      card.dataset.tipo = inc.tipo;
      card.style.setProperty("--c", color(inc.tipo));
      card.innerHTML = `<div class="capture-img"><img alt="" src="${guardada.img}">
          <span class="capture-badge">${svg(AVISO_ICONO)}${esc(TIPOS[inc.tipo].aviso)}</span><span class="capture-live">EN CURSO</span></div>
        <div class="capture-body"><div class="capture-title">${esc(inc.mensaje)}</div>
          <div class="capture-meta"><span>Inicio <b class="m-ini"></b></span><span>Duración <b class="m-dur"></b></span><span>Conf. <b class="m-conf"></b></span></div></div>`;
      card.onclick = () => abrirVisor(inc.id);
      cont.prepend(card);
    }
    card.querySelector(".m-ini").textContent = reloj(inc.inicio_s, true);
    card.querySelector(".m-dur").textContent = `${inc.duracion_s.toFixed(1)} s`;
    card.querySelector(".m-conf").textContent = inc.conf_max ? `${Math.round(inc.conf_max * 100)}%` : "—";
    card.querySelector(".capture-live").hidden = !inc.activa;
    card.hidden = st.filtro !== "todas" && st.filtro !== inc.tipo;
  }
  $("#capturas-vacio").hidden = st.incid.size > 0;
  pintarFiltros();
}

function pintarFiltros() {
  const n = {};
  for (const i of st.incid.values()) n[i.tipo] = (n[i.tipo] || 0) + 1;
  const chips = [["todas", "Todas", st.incid.size], ...Object.entries(n).map(([t, k]) => [t, TIPOS[t].nombre, k])];
  $("#filtros").innerHTML = st.incid.size ? chips.map(([t, nom, k]) =>
    `<button class="chip ${st.filtro === t ? "on" : ""}" data-f="${t}">${nom}<span class="n">${k}</span></button>`).join("") : "";
}
$("#filtros").addEventListener("click", (e) => {
  const b = e.target.closest("[data-f]");
  if (!b) return;
  st.filtro = b.dataset.f;
  document.querySelectorAll(".capture").forEach((c) => (c.hidden = st.filtro !== "todas" && st.filtro !== c.dataset.tipo));
  pintarFiltros();
});

function abrirVisor(id) {
  const i = st.incid.get(id);
  $("#visor-img").src = i.img;
  $("#visor-texto").innerHTML = `<b>${esc(i.mensaje)}</b> · inicio ${reloj(i.inicio_s, true)} · duración ${i.duracion_s.toFixed(1)} s · confianza máx. ${Math.round((i.conf_max || 0) * 100)}%`;
  $("#visor").hidden = false;
}
document.querySelectorAll("[data-cerrar]").forEach((b) => b.addEventListener("click", () => b.closest(".modal").hidden = true));
document.addEventListener("keydown", (e) => e.key === "Escape" && document.querySelectorAll(".modal").forEach((m) => (m.hidden = true)));

/* ------------------------------------------------------------------ panel derecho */
function motivosHTML(motivos) {
  if (!motivos.length) return '<li class="reasons-empty">Sin motivos de sospecha</li>';
  return motivos.map((m) => {
    const veces = [m.veces ? `${m.veces} ${m.veces === 1 ? "vez" : "veces"}` : "", m.dudosas ? `${m.dudosas} dudosa${m.dudosas > 1 ? "s" : ""}` : ""].filter(Boolean).join(" + ");
    return `<li class="reason" style="--c:${color(m.tipo)}">
      <div class="reason-icon">${svg(TIPOS[m.tipo].icono)}</div>
      <div class="reason-text">${esc(m.mensaje)}</div>
      <div class="reason-pct">+${Math.round(m.aporte_pct)}%</div>
      <div class="reason-meta">${veces} · ${m.segundos.toFixed(0)} s en total</div>
      <div class="reason-bar"><span style="width:${Math.min(100, m.aporte_pct)}%"></span></div>
    </li>`;
  }).join("");
}

const COLOR_NIVEL = { bajo: "var(--ok)", medio: "var(--warn)", alto: "var(--bad)" };
function actualizarPanel(d) {
  const r = d.riesgo;
  st.riesgo = r;
  $("#riesgo-pct").textContent = Math.round(r.pct);
  const arco = $("#gauge-arco");
  arco.style.strokeDashoffset = 251.3 * (1 - r.pct / 100);
  arco.style.stroke = COLOR_NIVEL[r.nivel];
  const pill = $("#riesgo-nivel");
  pill.className = `pill nivel-${r.nivel}`;
  pill.textContent = r.nivel;
  $("#motivos").innerHTML = motivosHTML(r.motivos);

  const confirmadas = d.incidencias.length;
  $("#st-duracion").textContent = reloj(st.t);
  $("#st-incidencias").textContent = confirmadas;
  $("#st-dudosas").textContent = `${d.dudosas} dudosa${d.dudosas === 1 ? "" : "s"}`;
  $("#st-limpio").textContent = `${Math.round(d.pct_sin_incidencias)}%`;
  $("#st-fps").textContent = d.fps ? d.fps.toFixed(0) : "—";
  $("#st-lat").textContent = d.latencia_ms ? `fps · ${Math.round(d.latencia_ms)} ms/fotograma` : "fps del modelo";
  $("#hud-fps").textContent = `${st.modeloNombre || ""}${st.modeloNombre ? " · " : ""}${d.fps ? d.fps.toFixed(0) : "—"} FPS`;

  // línea de tiempo
  const total = Math.max(st.t, 1);
  $("#tl-fin").textContent = reloj(st.t);
  $("#linea").innerHTML = d.incidencias.map((i) =>
    `<div class="tl-seg" title="${esc(i.mensaje)} · ${reloj(i.inicio_s)}" style="--c:${color(i.tipo)};left:${(100 * i.inicio_s / total).toFixed(2)}%;width:${(100 * Math.max(i.duracion_s, 0.3) / total).toFixed(2)}%"></div>`).join("");

  if (d.senales) {
    pintarSenales(d.senales);
    const alertas = Object.entries(d.senales).filter(([, e]) => e === "alerta").map(([t]) => TIPOS[t].aviso);
    $("#alerta").hidden = !alertas.length;
    $("#alerta-texto").textContent = alertas.join(" · ");
    ui.escenario.classList.toggle("alerting", alertas.length > 0);
  }
  pintarCapturas(d.incidencias);
}

/* ------------------------------------------------------------------ finalizar e informe */
async function finalizar() {
  st.activo = false;
  st.stream?.getTracks().forEach((t) => t.stop());
  st.stream = null;
  ui.video.pause();
  let d = null;
  try { d = await (await fetch("/api/finalizar", { method: "POST" })).json(); } catch { /* servidor caído */ }
  if (d) actualizarPanel({ ...d, senales: null });
  st.resumen = d;
  ui.escenario.classList.remove("alerting");
  $("#alerta").hidden = true;
  ui.hud.hidden = true;
  ui.detener.hidden = true;
  ui.vacio.hidden = false;
  ui.vacio.querySelector("h2").textContent = "Supervisión finalizada";
  ui.vacio.querySelector("p").innerHTML = "Revisa las capturas y descarga el informe. Para otro alumno, cambia el nombre y pulsa <strong>Iniciar supervisión</strong>.";
  ui.video.srcObject = null;
  [ui.sens, ui.pose, ui.camara, ui.modelo].forEach((x) => (x.disabled = false));
  pintarSenales();
  estado("done", "Finalizada");
  mostrarResumen();
}

function mostrarResumen() {
  const r = st.riesgo;
  $("#res-alumno").textContent = ui.alumno.value.trim() || "Alumno sin nombre";
  $("#res-meta").textContent = `${st.inicio.toLocaleString("es-ES")} · duración ${reloj(st.t)} · ${st.incid.size} incidencia${st.incid.size === 1 ? "" : "s"} · modelo ${st.modeloNombre || "—"}`;
  $("#res-pct").textContent = `${Math.round(r.pct)}%`;
  $("#res-nivel").textContent = `riesgo ${r.nivel}`;
  $("#res-score").style.setProperty("--c", COLOR_NIVEL[r.nivel]);
  $("#res-motivos").innerHTML = motivosHTML(r.motivos);
  $("#resumen").hidden = false;
}

$("#btn-informe").addEventListener("click", () => {
  const alumno = ui.alumno.value.trim() || "Alumno sin nombre";
  const r = st.riesgo;
  const filas = r.motivos.map((m) => `<tr><td><span class="dot" style="background:${color(m.tipo)}"></span>${esc(m.mensaje)}</td><td>${m.veces}</td><td>${m.dudosas}</td><td>${m.segundos.toFixed(0)} s</td><td><b>+${Math.round(m.aporte_pct)}%</b></td></tr>`).join("")
    || '<tr><td colspan="5">Sin incidencias</td></tr>';
  const capturas = [...st.incid.values()].sort((a, b) => a.inicio_s - b.inicio_s).map((i) => `
    <figure><img src="${i.img}" alt=""><figcaption><b style="color:${color(i.tipo)}">⚠ ${esc(i.mensaje)}</b><br>
    Inicio ${reloj(i.inicio_s, true)} · duración ${i.duracion_s.toFixed(1)} s · confianza máx. ${Math.round((i.conf_max || 0) * 100)}%</figcaption></figure>`).join("");
  const nivelCol = { bajo: "#2fbf71", medio: "#f0a531", alto: "#ef4f5a" }[r.nivel];
  const html = `<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>Informe · ${esc(alumno)}</title><style>
    body{font:14px/1.5 "Segoe UI",system-ui,sans-serif;color:#1b2130;max-width:980px;margin:32px auto;padding:0 24px}
    h1{font-size:24px;margin:0}.sub{color:#667;margin:4px 0 24px}.top{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #e3e6ee;padding-bottom:18px}
    .score{width:110px;height:110px;border-radius:50%;border:7px solid ${nivelCol};display:flex;flex-direction:column;align-items:center;justify-content:center}
    .score b{font-size:30px}.score small{text-transform:uppercase;font-size:11px;color:#667}
    table{width:100%;border-collapse:collapse;margin:18px 0}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #eceef3}th{font-size:12px;color:#667;text-transform:uppercase}
    .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:8px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
    figure{margin:0;border:1px solid #e3e6ee;border-radius:10px;overflow:hidden}figure img{width:100%;display:block}figcaption{padding:8px 12px;font-size:13px;color:#445}
    .nota{background:#f4f6fb;border-left:4px solid #4f7cff;padding:10px 14px;border-radius:6px;color:#445;font-size:13px}</style></head><body>
    <div class="top"><div><h1>Informe de supervisión · ${esc(alumno)}</h1><p class="sub">${st.inicio.toLocaleString("es-ES")} · duración ${reloj(st.t, true)} · ${st.incid.size} incidencias confirmadas · modelo ${esc(st.modeloNombre || "—")}</p></div>
    <div class="score"><b>${Math.round(r.pct)}%</b><small>riesgo ${r.nivel}</small></div></div>
    <h2>Motivos</h2><table><tr><th>Motivo</th><th>Veces</th><th>Dudosas</th><th>Tiempo</th><th>Aporte</th></tr>${filas}</table>
    <p class="nota">El índice de riesgo es orientativo y sirve para priorizar la revisión: <b>no es una prueba de copia</b>. Cada incidencia debe comprobarse en su captura. La decisión corresponde al docente.</p>
    <h2>Capturas</h2><div class="grid">${capturas || "<p>Sin capturas.</p>"}</div></body></html>`;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([html], { type: "text/html" }));
  a.download = `informe_${alumno.replace(/[^\p{L}\p{N}]+/gu, "_")}_${st.inicio.toISOString().slice(0, 10)}.html`;
  a.click();
});

/* ------------------------------------------------------------------ modelo */
const NOMBRE_CLASE = { movil: "móvil", auriculares: "auriculares", papel: "papel" };
function pintarClases(clases) {
  $("#modelo-clases").textContent = clases?.length ? `· ${clases.map((c) => NOMBRE_CLASE[c] || c).join(", ")}` : "";
}
async function cargarModelos() {
  try {
    const d = await (await fetch("/api/modelos")).json();
    ui.modelo.innerHTML = d.modelos.map((m) =>
      `<option value="${esc(m.archivo)}" ${m.activo ? "selected" : ""}>${esc(m.nombre)} · ${esc(m.fecha)}</option>`).join("")
      || '<option value="">No hay modelos en weights/</option>';
    const act = d.modelos.find((m) => m.activo);
    st.modeloNombre = act ? act.archivo.replace(/\.pt$/, "") : "";
    pintarClases(d.clases);
  } catch { /* sin servidor */ }
}
ui.modelo.addEventListener("change", async () => {
  const archivo = ui.modelo.value;
  ui.modelo.disabled = ui.iniciar.disabled = true;
  $("#modelo-clases").textContent = "· cargando…";
  try {
    const r = await fetch("/api/modelo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ archivo }) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.status);
    st.modeloNombre = archivo.replace(/\.pt$/, "");
    pintarClases(d.clases);
    aviso("Modelo cargado", `${ui.modelo.selectedOptions[0].textContent.split(" · ")[0]}`, "var(--accent)");
  } catch (e) {
    aviso("No se pudo cargar el modelo", String(e.message || e), "var(--bad)");
    await cargarModelos();
  } finally {
    ui.modelo.disabled = ui.iniciar.disabled = false;
  }
});
ui.modelo.addEventListener("focus", () => !st.activo && cargarModelos());

function aviso(titulo, texto, col) {
  const n = document.createElement("div");
  n.className = "toast";
  n.style.setProperty("--c", col);
  n.innerHTML = `<div class="toast-icon">${svg('<path d="M12 3.5l7.5 4.3v8.4L12 20.5l-7.5-4.3V7.8z"/><path d="M12 12v8.5M4.5 7.8L12 12l7.5-4.2"/>')}</div><div><b>${esc(titulo)}</b><span>${esc(texto)}</span></div>`;
  $("#avisos").appendChild(n);
  setTimeout(() => { n.classList.add("out"); setTimeout(() => n.remove(), 320); }, 3500);
}

/* ------------------------------------------------------------------ eventos */
ui.iniciar.addEventListener("click", () => iniciarCamara());
ui.detener.addEventListener("click", () => finalizar());
$("#btn-video").addEventListener("click", () => $("#archivo").click());
$("#archivo").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) iniciarVideo(URL.createObjectURL(f), f.name);
  e.target.value = "";
});
ui.sens.addEventListener("input", () => ($("#sens-valor").textContent = parseFloat(ui.sens.value).toFixed(2)));
ui.pose.addEventListener("change", () => pintarSenales());
ui.camara.addEventListener("focus", listarCamaras);

(async function init() {
  pintarSenales();
  requestAnimationFrame(pintarOverlay);
  await cargarModelos();
  try {
    const info = await (await fetch("/api/info")).json();
    ui.sens.value = info.conf;
    $("#sens-valor").textContent = Number(info.conf).toFixed(2);
    if (!info.pose) { ui.pose.checked = false; ui.pose.disabled = true; pintarSenales(); }
    const q = new URLSearchParams(location.search);
    if (q.get("demo") && info.demo) {
      ui.video.addEventListener("loadedmetadata", () => { if (q.get("t")) ui.video.currentTime = parseFloat(q.get("t")); }, { once: true });
      iniciarVideo("/demo.mp4", "vídeo de prueba");
    }
  } catch {
    mostrarError("No hay conexión con el servidor de análisis. Arráncalo con: python -m web.servidor");
  }
  listarCamaras();
})();

/* ------------------------------------------------------------------ preferencia de visualización */
function alternarO() {
  st.o = !st.o;
  localStorage.setItem("vg.pref.o", st.o ? "1" : "0");
  document.querySelector(".brand-mark").classList.toggle("o", st.o);
}
document.querySelector(".brand-mark").classList.toggle("o", st.o);
document.querySelector(".brand-mark").addEventListener("click", (e) => e.detail === 3 && alternarO());
document.addEventListener("keydown", (e) => e.altKey && e.shiftKey && e.code === "KeyO" && (e.preventDefault(), alternarO()));
