// Interactive d3.brushX() timeline window selector (adapted from drywet-explorer/site/components/timezoom.js).

export function timeRangeSlider({d3, width = 820, rows, initialRange = null, onChange}) {
  const n = rows.length;
  const height = 64, top = 6, bottom = 18, left = 44, right = 14;
  const x = d3.scaleLinear([0, n], [left, width - right]);
  const y = d3.scaleLinear([-3.0, 3.0], [height - bottom, top]).clamp(true);

  const svg = d3
    .create("svg")
    .attr("width", width)
    .attr("height", height)
    .style("display", "block")
    .style("max-width", "100%");

  const valid = rows.map((d, i) => ({i, spi: isFinite(d.spi_3) ? d.spi_3 : 0}));
  const area = (sign, fill) =>
    svg
      .append("path")
      .attr("fill", fill)
      .attr(
        "d",
        d3
          .area()
          .x((d) => x(d.i + 0.5))
          .y0(y(0))
          .y1((d) => y(sign > 0 ? Math.max(0, d.spi) : Math.min(0, d.spi)))(valid)
      );

  area(1, "#2d6a4f");
  area(-1, "#d97706");
  svg
    .append("line")
    .attr("x1", left)
    .attr("x2", width - right)
    .attr("y1", y(0))
    .attr("y2", y(0))
    .attr("stroke", "#888");

  // Year ticks every 5 years
  const ticks = rows
    .map((d, i) => ({i, year: d.year, month: d.month}))
    .filter((d) => d.month === 1 && d.year % 5 === 0);
  svg
    .append("g")
    .selectAll("text")
    .data(ticks)
    .join("text")
    .attr("x", (d) => x(d.i))
    .attr("y", height - 3)
    .attr("font-size", 10)
    .attr("fill", "currentColor")
    .attr("text-anchor", "middle")
    .text((d) => d.year);

  const minSpan = 12;
  const clamp = (a, b) => {
    const span = Math.max(minSpan, Math.min(n, Math.round(b - a)));
    const start = Math.max(0, Math.min(n - span, Math.round(a)));
    return [start, start + span - 1];
  };

  let current = initialRange || [0, n - 1];
  const brush = d3
    .brushX()
    .extent([
      [left, top],
      [width - right, height - bottom],
    ])
    .handleSize(10);

  const g = svg.append("g");
  const show = ([a, b]) => g.call(brush.move, [x(a), x(b + 1)]);

  brush.on("end", (event) => {
    if (!event.sourceEvent) return;
    if (!event.selection) return show(current);
    const [a, b] = clamp(x.invert(event.selection[0]), x.invert(event.selection[1]));
    current = [a, b];
    show(current);
    onChange(a, b);
  });

  g.call(brush);
  g.select(".selection").attr("fill", "#2d6a4f").attr("fill-opacity", 0.18).attr("stroke", "#2d6a4f");
  g.selectAll(".handle").attr("fill", "#2d6a4f").attr("fill-opacity", 0.75).attr("rx", 3);
  show(current);
  return svg.node();
}
