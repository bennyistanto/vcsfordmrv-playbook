// Shared chart export, formatting, and badge helpers for vcsfordmrv-playbook (adapted from xdssat).

const NS = "http://www.w3.org/2000/svg";
const FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";
const INK = "#1b2420";

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

function svgSize(svg) {
  const w = parseFloat(svg.getAttribute("width"));
  const h = parseFloat(svg.getAttribute("height"));
  if (isFinite(w) && isFinite(h)) return [w, h];
  const r = svg.getBoundingClientRect();
  return [r.width || 640, r.height || 400];
}

function swatchesBlock(node, maxWidth) {
  const items = [...node.querySelectorAll("[class$='-swatch']")];
  if (!items.length) return null;
  const g = el("g");
  let x = 0, y = 0;
  const lineH = 18;
  for (const s of items) {
    const sv = s.querySelector("svg");
    const shape = sv && sv.querySelector("rect, circle, path, line");
    let fill = (sv && sv.getAttribute("fill")) || "";
    if (!fill || fill === "currentColor") {
      const cs = shape ? getComputedStyle(shape) : null;
      fill = cs ? (cs.fill && cs.fill !== "none" ? cs.fill : cs.stroke) : "#888";
    }
    const label = s.textContent.trim();
    const w = 15 + 6 + label.length * 6.6 + 14;
    if (x + w > maxWidth && x > 0) { x = 0; y += lineH; }
    el("rect", {x, y, width: 15, height: 15, fill}, g);
    const t = el("text", {x: x + 21, y: y + 12, fill: INK, "font-size": 12, "font-family": FONT}, g);
    t.textContent = label;
    x += w;
  }
  return {g, h: y + lineH + 4};
}

function textBlock(text, size, weight) {
  const g = el("g");
  const t = el("text", {x: 0, y: size, fill: INK, "font-size": size, "font-weight": weight, "font-family": FONT}, g);
  t.textContent = text;
  return {g, h: size + 8};
}

export function toSVG(node) {
  if (node.tagName.toLowerCase() === "svg") {
    const c = node.cloneNode(true);
    const [w, h] = svgSize(node);
    const root = el("svg", {xmlns: NS, width: w, height: h, viewBox: `0 0 ${w} ${h}`});
    root.setAttribute("style", `color:${INK};font-family:${FONT};background:#fff`);
    el("rect", {width: w, height: h, fill: "#ffffff"}, root);
    c.setAttribute("x", 0); c.setAttribute("y", 0);
    root.appendChild(c);
    return {svg: root, w, h};
  }
  const svgs = [...node.querySelectorAll("svg")].filter(s => !s.closest("[class$='-swatch']"));
  let width = Math.max(320, ...svgs.map(s => svgSize(s)[0]));
  const blocks = [];
  const walk = (n) => {
    for (const ch of n.children) {
      const tag = ch.tagName.toLowerCase();
      if (tag === "svg") {
        const [w, h] = svgSize(ch);
        const c = ch.cloneNode(true);
        c.setAttribute("width", w); c.setAttribute("height", h);
        blocks.push({node: c, h, svg: true});
      } else if (ch.querySelector && ch.querySelector("[class$='-swatch']") && /swatches/.test(ch.className)) {
        const b = swatchesBlock(ch, width);
        if (b) blocks.push({node: b.g, h: b.h});
      } else if (/^h[1-6]$/.test(tag)) {
        const b = textBlock(ch.textContent.trim(), 15, 600); blocks.push({node: b.g, h: b.h});
      } else if (tag === "figcaption") {
        const b = textBlock(ch.textContent.trim(), 11, 400); blocks.push({node: b.g, h: b.h});
      } else if (ch.children.length) {
        walk(ch);
      } else if (ch.textContent.trim()) {
        const b = textBlock(ch.textContent.trim(), 12, 400); blocks.push({node: b.g, h: b.h});
      }
    }
  };
  walk(node);
  const total = blocks.reduce((a, b) => a + b.h + 4, 0);
  const root = el("svg", {xmlns: NS, width, height: total, viewBox: `0 0 ${width} ${total}`});
  root.setAttribute("style", `color:${INK};font-family:${FONT};background:#fff`);
  el("rect", {width, height: total, fill: "#ffffff"}, root);
  let y = 0;
  for (const b of blocks) {
    if (b.svg) { b.node.setAttribute("x", 0); b.node.setAttribute("y", y); root.appendChild(b.node); }
    else { const g = el("g", {transform: `translate(0,${y})`}, root); g.appendChild(b.node); }
    y += b.h + 4;
  }
  return {svg: root, w: width, h: total};
}

function save(blob, filename) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

export function downloadSVG(node, name) {
  const {svg} = toSVG(node);
  const str = '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(svg);
  save(new Blob([str], {type: "image/svg+xml;charset=utf-8"}), `${name}.svg`);
}

export function downloadPNG(node, name, scale = 2) {
  const {svg, w, h} = toSVG(node);
  const str = new XMLSerializer().serializeToString(svg);
  const img = new Image();
  img.onload = () => {
    const c = document.createElement("canvas");
    c.width = Math.round(w * scale); c.height = Math.round(h * scale);
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, c.width, c.height);
    ctx.drawImage(img, 0, 0, c.width, c.height);
    c.toBlob(b => save(b, `${name}.png`), "image/png");
  };
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(str);
}

export function withDownload(chart, name, note = "") {
  const wrap = document.createElement("div");
  wrap.className = "dl-wrap";
  const card = document.createElement("div");
  card.className = "dl-chart";
  card.appendChild(chart);
  wrap.appendChild(card);
  const bar = document.createElement("div");
  bar.className = "dl-bar";
  for (const label of ["SVG", "PNG"]) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn btn-sm btn-outline-secondary";
    b.textContent = `Download ${label}`;
    b.onclick = () => (label === "SVG" ? downloadSVG(chart, name) : downloadPNG(chart, name));
    bar.appendChild(b);
  }
  if (note) {
    const s = document.createElement("span");
    s.className = "dl-note";
    s.textContent = note;
    bar.appendChild(s);
  }
  wrap.appendChild(bar);
  return wrap;
}

export const fmt = {
  int: (v) => (v == null || !isFinite(v) ? "-" : Math.round(v).toLocaleString("en-US")),
  d1: (v) => (v == null || !isFinite(v) ? "-" : Number(v).toFixed(1)),
  d2: (v) => (v == null || !isFinite(v) ? "-" : Number(v).toFixed(2)),
  d3: (v) => (v == null || !isFinite(v) ? "-" : Number(v).toFixed(3)),
  pct1: (v) => (v == null || !isFinite(v) ? "-" : `${Number(v).toFixed(1)}%`),
};

export function boxPolygon([w, s, e, n]) {
  return {
    type: "Feature",
    properties: {},
    geometry: {type: "Polygon", coordinates: [[[w, n], [e, n], [e, s], [w, s], [w, n]]]},
  };
}

export function statusSpan(status) {
  const s = String(status || "").toUpperCase();
  const cls = s === "PASS" ? "badge-pass" : s === "WARN" ? "badge-warn" : "badge-fail";
  const span = document.createElement("span");
  span.className = cls;
  span.textContent = s;
  return span;
}
