// Run with: node --test tests/test_visualizer_errors.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

function visualizer() {
  const elements = new Map();
  const element = (tagName = "div") => ({
    tagName, attributes: {},
    children: [], value: "", scrollTop: 0, style: {}, html: "",
    listeners: {}, addEventListener(name, listener) { this.listeners[name] = listener; },
    setAttribute(name, value) { this.attributes[name] = value; },
    append(...children) { this.children.push(...children); },
    replaceChildren() { this.children = []; },
    insertAdjacentHTML(position, html) { this.html += html; },
  });
  const context = vm.createContext({Intl, Date, Map, Set, document: {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, element());
      return elements.get(id);
    },
    createElement: element, createElementNS(namespace, name) { return element(name); },
    querySelectorAll() { return []; },
  }});
  const source = fs.readFileSync(path.join(__dirname, "../ml/visualizer/app.js"), "utf8");
  // Load the real UI functions without starting network requests or the map.
  vm.runInContext(source.replace(/\ninit\(\);\s*$/, "\n"), context);
  const ui = vm.runInContext("({state, predictionError, errorBadge, renderList, renderMarkers, renderDetail, drawSparkline})", context);
  ui.state.meta = {locations: {}};
  ui.state.day = {timestamps: [100]};
  ui.state.observed.set(100, {source: "observed", rides: []});
  return {...ui, context, elements};
}

test("all-park live refresh submits one action and displays global progress", async () => {
  const ui = visualizer();
  const requests = [];
  ui.context.recordAction = (path, body) => requests.push([path, JSON.parse(body)]);
  vm.runInContext(`
    api = async (path, options) => { recordAction(path, options.body); };
    pollTask = async () => renderAllLive({id: "job", state: "running", current: 2, total: 10});
  `, ui.context);
  const click = ui.elements.get("live-all-data").listeners.click;
  await click();
  assert.deepEqual(requests, [["/api/action", {action: "live-all"}]]);
  assert.equal(ui.elements.get("live-all-data").disabled, true);
  assert.match(ui.elements.get("live-all-status").textContent, /2\/10 parks processed/);
  await click();
  assert.equal(requests.length, 1);
  assert.equal(vm.runInContext('renderAllLive({id: "job", state: "complete", current: 10, total: 10})', ui.context), true);
  assert.equal(ui.elements.get("live-all-data").disabled, false);
  assert.match(ui.elements.get("live-all-status").textContent, /all 10 parks/);
});

const ride = (wait, status = "OPERATING", id = "a") => ({id, name: "Ride A", wait, status});
const frame = {source: "predicted", timestamp: 100};
function actual(ui, row) { ui.state.observed.get(100).rides = [row]; }

test("numeric error uses prediction minus actual, zero waits, and absolute severity thresholds", () => {
  const ui = visualizer();
  for (const [predicted, recorded, label, severity] of [
    [0, 0, "0 min", "small"], [5, 0, "+5 min", "small"], [0, 5, "-5 min", "small"],
    [30, 20, "+10 min", "medium"], [0, 15, "-15 min", "medium"],
    [20, 0, "+20 min", "large"], [0, 300, "-300 min", "large"],
  ]) {
    actual(ui, ride(recorded));
    const error = ui.predictionError(ride(predicted), frame);
    assert.equal(error.label, label);
    assert.equal(error.severity, severity);
    assert.ok(error.title.includes(`recorded ${recorded} min`));
  }
});

test("numeric versus closed/down/refurbishment mismatches are red in both directions", () => {
  const ui = visualizer();
  for (const status of ["CLOSED", "DOWN", "REFURBISHMENT"]) {
    for (const [predicted, recorded] of [[ride(0), ride(null, status)], [ride(null, status), ride(0)]]) {
      actual(ui, recorded);
      const error = ui.predictionError(predicted, frame);
      assert.equal(error.label, "Mismatch");
      assert.equal(error.severity, "large");
    }
    actual(ui, ride(null, status));
    assert.equal(ui.predictionError(ride(null, status), frame).label, "Match");
  }
  actual(ui, ride(null, "DOWN"));
  assert.equal(ui.predictionError(ride(null, "CLOSED"), frame).severity, "large");
});

test("overflow compares tokens without inventing a numeric error", () => {
  const ui = visualizer();
  actual(ui, ride("300+"));
  assert.equal(ui.predictionError(ride("300+"), frame).label, "Match");
  assert.equal(ui.predictionError(ride(300), frame).label, "Mismatch");
  actual(ui, ride(300));
  assert.equal(ui.predictionError(ride("300+"), frame).severity, "large");
});

test("unknown, missing, interpolated, pending and non-predicted values have no error", () => {
  const ui = visualizer();
  for (const status of ["MISSING", "UNKNOWN"]) {
    actual(ui, ride(null, status));
    assert.equal(ui.predictionError(ride(10), frame), null);
    actual(ui, ride(10));
    assert.equal(ui.predictionError(ride(null, status), frame), null);
  }
  for (const source of ["observed", "interpolated", "missing", "break"]) {
    assert.equal(ui.predictionError(ride(10), {...frame, source}), null);
  }
  assert.equal(ui.predictionError(ride(10), {...frame, pending: true}), null);
  ui.state.observed.get(100).source = "interpolated";
  assert.equal(ui.predictionError(ride(10), frame), null);
  ui.state.observed.clear();
  assert.equal(ui.errorBadge(ride(10), frame), "");
});

test("comparison matches actuals by ride ID and exact timestamp", () => {
  const ui = visualizer();
  actual(ui, ride(100, "OPERATING", "other"));
  assert.equal(ui.predictionError(ride(10), frame), null);
  actual(ui, ride(5));
  assert.equal(ui.predictionError(ride(10), {...frame, timestamp: 101}), null);
  assert.equal(ui.predictionError(ride(10), frame).label, "+5 min");
});

test("list, map pins, tooltips and details display the same error and recorded value", () => {
  const ui = visualizer();
  const predicted = ride(30);
  actual(ui, ride(20));
  ui.renderList([predicted], frame);
  const row = ui.elements.get("ride-list").children[0];
  assert.match(row.children[1].html, /prediction-error medium/);
  assert.match(row.children[1].html, /\+10 min/);
  assert.match(row.children[1].html, /recorded 20 min/);

  const marker = {setIcon(icon) { this.icon = icon; }, setTooltipContent(text) { this.tooltip = text; }, setZIndexOffset() {}};
  ui.state.map = {};
  ui.state.meta.locations.a = {latitude: 33.81, longitude: -117.92};
  ui.state.markers.set("a", marker);
  ui.context.L = {divIcon: options => options};
  ui.renderMarkers([predicted], frame);
  assert.match(marker.icon.html, /\+10m/);
  assert.match(marker.tooltip, /recorded 20 min/);

  ui.renderDetail(predicted, frame);
  assert.match(ui.elements.get("detail-wait").html, /\+10 min/);
  assert.match(ui.elements.get("detail-meta").textContent, /recorded 20 min/);
});

test("unavailable forecasts show status and probabilities without numeric wait ranges", () => {
  const ui = visualizer();
  for (const status of ["DOWN", "CLOSED"]) {
    const predicted = {...ride(null, status), down_probability: .6, closed_probability: .3};
    ui.renderDetail(predicted, frame);
    assert.equal(ui.elements.get("detail-wait").textContent, status === "DOWN" ? "Down" : "Closed");
    assert.match(ui.elements.get("detail-meta").textContent, /60% down · 30% closed/);
    assert.doesNotMatch(ui.elements.get("detail-meta").textContent, /min p10/);
  }
});

test("forecast charts overlay recorded waits by timestamp and ride on a shared vertical scale", () => {
  const ui = visualizer();
  ui.state.day = {timestamps: [100, 400, 700, 1000]};
  ui.state.cutoff = 400;
  ui.state.observed.set(100, {source: "observed", rides: [ride(5)]});
  ui.state.observed.set(400, {source: "observed", rides: [ride(200, "OPERATING", "other"), ride(0)]});
  ui.state.observed.set(700, {source: "observed", rides: [ride(100)]});
  for (const tick of [400, 700, 1000]) {
    ui.state.predicted.set(tick, {timestamp: tick, source: "predicted", rides: [ride(20)]});
  }
  ui.drawSparkline("a");
  const svg = ui.elements.get("sparkline");
  const overlays = svg.children.filter(node => node.attributes["data-series"] === "actual");
  const segments = overlays.filter(node => node.tagName === "line");
  assert.equal(segments.length, 1);
  assert.equal(segments[0].attributes.y1, 78);
  assert.equal(segments[0].attributes.y2, 14);
  assert.equal(segments[0].attributes.opacity, .6);
  assert.ok(svg.children.some(node => node.textContent === 100));
  assert.ok(svg.children.some(node => node.textContent === "Forecast"));
  assert.ok(svg.children.some(node => node.textContent === "Recorded"));
  assert.match(svg.attributes["aria-label"], /translucent recorded curve/);
  assert.equal(ui.state.predicted.get(700).rides[0].wait, 20);
  assert.equal(ui.state.observed.get(700).rides[0].wait, 100);
});

test("recorded overlays preserve gaps for statuses, interpolation, missing ticks and overflow", () => {
  const ui = visualizer();
  ui.state.cutoff = 100;
  ui.state.day = {timestamps: [100, 400, 700, 1000, 1300, 1600, 1900, 2500]};
  const actuals = [
    ride(0), ride(null, "DOWN"), ride(null, "UNKNOWN"), ride(25),
    null, ride("300+"), ride(5), ride(10),
  ];
  for (const [index, tick] of ui.state.day.timestamps.entries()) {
    ui.state.predicted.set(tick, {timestamp: tick, source: "predicted", rides: [ride(20)]});
    if (actuals[index]) {
      ui.state.observed.set(tick, {source: tick === 1000 ? "interpolated" : "observed", rides: [actuals[index]]});
    }
  }
  ui.drawSparkline("a");
  const overlays = ui.elements.get("sparkline").children.filter(node => node.attributes["data-series"] === "actual");
  assert.equal(overlays.filter(node => node.tagName === "circle").length, 3);
  assert.equal(overlays.filter(node => node.tagName === "line").length, 0);
});

test("live and pending forecasts show no recorded overlay and redraws clear previous comparisons", () => {
  const ui = visualizer();
  ui.state.cutoff = 400;
  ui.state.day = {timestamps: [100, 400, 700]};
  ui.state.observed.set(100, {source: "observed", rides: [ride(5)]});
  ui.state.observed.set(400, {source: "observed", rides: [ride(10)]});
  ui.state.predicted.set(400, {timestamp: 400, source: "predicted", rides: [ride(20)]});
  ui.drawSparkline("a");
  assert.ok(ui.elements.get("sparkline").children.some(node => node.attributes["data-series"] === "actual"));
  ui.state.predicted.clear();
  ui.drawSparkline("a");
  assert.ok(ui.elements.get("sparkline").children.every(node => node.attributes["data-series"] !== "actual"));
  assert.ok(ui.elements.get("sparkline").children.every(node => node.textContent !== "Recorded"));
  assert.doesNotMatch(ui.elements.get("sparkline").attributes["aria-label"], /overlay|translucent/);
});
