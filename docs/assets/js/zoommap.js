// Zoomable 250 m Jambi <canvas> + non-scaling SVG vector overlay map (inspired by drywet-explorer).
// Works 100% offline inside Quarto Observable JS with zero tile servers:
// - Draws all 8,910 cells on a crisp pixelated <canvas> (1 pixel per 250 m cell)
// - Layers non-scaling SVG vector outlines (kecamatan, peatland edge, Kawasan Hutan, parcels, VVB plots)
// - Provides wheel zoom, drag pan, +, −, Reset buttons, live cell hover readout, and PNG export.

function parseHexRGB(hex) {
  if (!hex || hex === "transparent" || hex === "none") return [0, 0, 0, 0];
  const h = hex.replace("#", "");
  if (h.length === 3) {
    return [parseInt(h[0] + h[0], 16), parseInt(h[1] + h[1], 16), parseInt(h[2] + h[2], 16), 255];
  }
  return [
    parseInt(h.slice(0, 2), 16),
    parseInt(h.slice(2, 4), 16),
    parseInt(h.slice(4, 6), 16),
    h.length === 8 ? parseInt(h.slice(6, 8), 16) : 255,
  ];
}

export function drawGridZoomMap({
  d3,
  gridMeta,
  rows,
  colorOf,
  describe,
  overlays = [],
  points = [],
  legend = [],
  width = 640,
  filename,
  downloadName = "jambi-map",
  idleText = "Hover any 250 m cell to inspect values. Scroll or use +/− to zoom; drag to pan.",
}) {
  const outName = filename || downloadName;
  const {nx, ny, bounds_wgs84} = gridMeta;
  const [west, south, east, north] = bounds_wgs84;
  const height = Math.round((width * ny) / nx);
  const MAX_ZOOM = 12;

  // Build crisp 1-pixel-per-cell canvas
  const canvas = document.createElement("canvas");
  canvas.width = nx;
  canvas.height = ny;
  canvas.style.cssText = `width:${width}px;height:${height}px;display:block;image-rendering:pixelated;`;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(nx, ny);
  const px = img.data;

  const lookup = new Array(nx * ny).fill(null);
  for (const r of rows) {
    const idx = r.row * nx + r.col;
    if (idx < 0 || idx >= nx * ny) continue;
    lookup[idx] = r;
    const c = colorOf(r);
    const [R, G, B, A] = Array.isArray(c) ? c : parseHexRGB(c);
    const p = idx * 4;
    px[p] = R;
    px[p + 1] = G;
    px[p + 2] = B;
    px[p + 3] = A;
  }
  ctx.putImageData(img, 0, 0);

  // Equirectangular projection matching the 250 m grid bounding box
  const sx = (lon) => ((lon - west) / (east - west)) * width;
  const sy = (lat) => ((north - lat) / (north - south)) * height;
  const path = d3.geoPath(
    d3.geoTransform({
      point(x, y) {
        this.stream.point(sx(x), sy(y));
      },
    })
  );

  // Non-scaling SVG vector overlay stack
  const svg = d3
    .create("svg")
    .attr("width", width)
    .attr("height", height)
    .style("position", "absolute")
    .style("left", 0)
    .style("top", 0)
    .style("pointer-events", "none")
    .style("overflow", "visible");

  for (const ov of overlays) {
    if (!ov?.data?.features?.length) continue;
    svg
      .append("g")
      .selectAll("path")
      .data(ov.data.features)
      .join("path")
      .attr("d", path)
      .attr("fill", ov.fill || "none")
      .attr("fill-opacity", ov.fillOpacity ?? 0)
      .attr("stroke", ov.stroke || "#111")
      .attr("stroke-opacity", ov.strokeOpacity ?? 0.9)
      .attr("stroke-dasharray", ov.dash || null)
      .attr("data-w", ov.strokeWidth ?? 1.2)
      .attr("stroke-linejoin", "round");
    if (ov.labelProp) {
      svg
        .append("g")
        .selectAll("text")
        .data(ov.data.features)
        .join("text")
        .attr("x", (d) => path.centroid(d)[0])
        .attr("y", (d) => {
          const b = path.bounds(d);
          return b[0][1] < 16 ? b[1][1] + 12 : b[0][1] - 4;
        })
        .attr("text-anchor", "middle")
        .attr("fill", ov.labelColor || "#111827")
        .attr("stroke", "#ffffff")
        .attr("stroke-linejoin", "round")
        .attr("paint-order", "stroke")
        .attr("font-family", "system-ui, -apple-system, sans-serif")
        .attr("font-weight", 700)
        .attr("data-fs", ov.labelSize ?? 10.5)
        .attr("data-lw", 3.0)
        .text((d) => {
          const raw = d.properties?.[ov.labelProp] ?? "";
          return ov.labelFormat ? ov.labelFormat(raw) : String(raw).replace(/^JAMBI-/, "");
        });
    }
  }

  // Optional point markers (e.g., VVB targeted field-verification plots)
  if (points && points.length) {
    svg
      .append("g")
      .selectAll("circle")
      .data(points)
      .join("circle")
      .attr("cx", (d) => sx(d.lon))
      .attr("cy", (d) => sy(d.lat))
      .attr("fill", (d) => d.fill || "#111")
      .attr("stroke", (d) => d.stroke || "#fff")
      .attr("data-r", (d) => d.r ?? 4.2)
      .attr("data-w", 1.2);
  }

  const paths = svg.selectAll("path");
  const circles = svg.selectAll("circle");
  const labels = svg.selectAll("text");
  const rescaleStrokes = (k) => {
    paths.attr("stroke-width", function () {
      return +this.getAttribute("data-w") / k;
    });
    circles
      .attr("r", function () {
        return +this.getAttribute("data-r") / Math.sqrt(k);
      })
      .attr("stroke-width", function () {
        return +this.getAttribute("data-w") / k;
      });
    labels
      .attr("font-size", function () {
        return `${+this.getAttribute("data-fs") / Math.sqrt(k)}px`;
      })
      .attr("stroke-width", function () {
        return +this.getAttribute("data-lw") / Math.sqrt(k);
      });
  };
  rescaleStrokes(1);

  const stage = document.createElement("div");
  stage.style.cssText = `position:absolute;left:0;top:0;width:${width}px;height:${height}px;transform-origin:0 0;`;
  stage.append(canvas, svg.node());

  const frame = document.createElement("div");
  frame.className = "zoom-map-frame";
  frame.style.width = `${width}px`;
  frame.style.height = `${height}px`;
  frame.append(stage);

  const hover = document.createElement("div");
  hover.className = "map-hover-bar";
  hover.textContent = idleText;

  frame.addEventListener("mousemove", (e) => {
    const r = canvas.getBoundingClientRect();
    const col = Math.floor(((e.clientX - r.left) / r.width) * nx);
    const row = Math.floor(((e.clientY - r.top) / r.height) * ny);
    if (col < 0 || col >= nx || row < 0 || row >= ny) {
      hover.textContent = idleText;
      return;
    }
    const cell = lookup[row * nx + col];
    hover.textContent = cell ? describe(cell) : idleText;
  });
  frame.addEventListener("mouseleave", () => {
    hover.textContent = idleText;
  });

  // d3.zoom() interaction (+ / − / Reset buttons)
  const zoom = d3
    .zoom()
    .scaleExtent([1, MAX_ZOOM])
    .translateExtent([
      [0, 0],
      [width, height],
    ])
    .extent([
      [0, 0],
      [width, height],
    ])
    .filter((e) => !e.target.closest?.(".map-buttons") && (!e.button || e.type === "wheel"))
    .on("zoom", (e) => {
      const t = e.transform;
      stage.style.transform = `translate(${t.x}px,${t.y}px) scale(${t.k})`;
      rescaleStrokes(t.k);
      resetBtn.disabled = t.k <= 1.001;
      outBtn.disabled = t.k <= 1.001;
      inBtn.disabled = t.k >= MAX_ZOOM - 0.01;
    });

  const zsel = d3.select(frame).call(zoom);
  const mkBtn = (label, title, fn) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.title = title;
    b.onclick = (e) => {
      e.stopPropagation();
      fn();
    };
    return b;
  };
  const inBtn = mkBtn("+", "Zoom in", () => zsel.transition().duration(150).call(zoom.scaleBy, 1.6));
  const outBtn = mkBtn("−", "Zoom out", () => zsel.transition().duration(150).call(zoom.scaleBy, 1 / 1.6));
  const resetBtn = mkBtn("Reset", "Reset zoom", () =>
    zsel.transition().duration(150).call(zoom.transform, d3.zoomIdentity)
  );
  outBtn.disabled = true;
  resetBtn.disabled = true;

  const btnBar = document.createElement("div");
  btnBar.className = "map-buttons";
  btnBar.append(inBtn, outBtn, resetBtn);
  frame.append(btnBar);

  // Assemble shell with legend + PNG export bar
  const shell = document.createElement("div");
  shell.className = "zoom-map-shell";

  if (legend && legend.length) {
    const legRow = document.createElement("div");
    legRow.className = "map-legend-row";
    for (const item of legend) {
      const sw = document.createElement("span");
      sw.className = "map-legend-swatch";
      const bx = document.createElement("span");
      bx.className = "map-legend-box";
      bx.style.background = item.color;
      if (item.border) bx.style.border = `2px solid ${item.border}`;
      sw.append(bx, document.createTextNode(item.label));
      legRow.append(sw);
    }
    shell.append(legRow);
  }

  shell.append(frame, hover);

  // Standalone PNG download button compositing canvas + SVG overlay
  const dlBar = document.createElement("div");
  dlBar.className = "dl-bar";
  const pngBtn = document.createElement("button");
  pngBtn.type = "button";
  pngBtn.className = "btn btn-sm btn-outline-secondary";
  pngBtn.textContent = "Download PNG";
  pngBtn.onclick = () => {
    const out = document.createElement("canvas");
    const scale = 2;
    out.width = width * scale;
    out.height = height * scale;
    const octx = out.getContext("2d");
    octx.imageSmoothingEnabled = false;
    octx.fillStyle = "#ffffff";
    octx.fillRect(0, 0, out.width, out.height);
    octx.drawImage(canvas, 0, 0, out.width, out.height);
    const svgStr = new XMLSerializer().serializeToString(svg.node());
    const imgSvg = new Image();
    imgSvg.onload = () => {
      octx.imageSmoothingEnabled = true;
      octx.drawImage(imgSvg, 0, 0, out.width, out.height);
      out.toBlob((blob) => {
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `${outName}.png`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      }, "image/png");
    };
    imgSvg.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svgStr);
  };
  const note = document.createElement("span");
  note.className = "dl-note";
  note.textContent = "250 m canonical AOI grid + crisp non-scaling SVG overlays (scroll/drag to zoom).";
  dlBar.append(pngBtn, note);
  shell.append(dlBar);

  return shell;
}
