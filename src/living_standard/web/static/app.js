"use strict";

const $ = (selector) => document.querySelector(selector);
const form = $("#form");
const SVG = "http://www.w3.org/2000/svg";

// The scale shows HDI 0.40-0.95, where every plausible value for the country sits.
const [LOW, HIGH] = [0.4, 0.95];
const x = (hdi) => ((Math.min(HIGH, Math.max(LOW, hdi)) - LOW) / (HIGH - LOW)) * 600;
const TIERS = [[0.4, "Low"], [0.55, "Medium"], [0.7, "High"], [0.8, "Very high"]];

function svg(tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text) node.textContent = text;
  $("#scale .bands").append(node);
}

function drawScale() {
  svg("rect", { class: "track", x: 0, y: 24, width: 600, height: 22, rx: 4 });
  for (const [bound, label] of TIERS) {
    if (bound > LOW) {
      svg("line", { class: "tick", x1: x(bound), x2: x(bound), y1: 24, y2: 46 });
      svg("text", { x: x(bound), y: 70, "text-anchor": "middle" }, bound.toFixed(2));
    }
    svg("text", { x: x(bound) + 4, y: 13 }, label);
  }
}

function showDimensions(dimensions) {
  $("#dimensions").hidden = !dimensions;
  if (!dimensions) return;
  const list = $("#dimensions dl");
  if (!list.children.length) {
    for (const name of Object.keys(dimensions)) {
      const label = document.createElement("dt");
      const bar = document.createElement("dd");
      const value = document.createElement("dd");
      label.textContent = name[0].toUpperCase() + name.slice(1);
      bar.className = "bar";
      bar.append(document.createElement("i"));
      value.dataset.dimension = name;
      list.append(label, bar, value);
    }
  }
  for (const [name, score] of Object.entries(dimensions)) {
    const value = list.querySelector(`[data-dimension="${name}"]`);
    value.textContent = score.toFixed(2);
    value.previousElementSibling.firstChild.style.width = `${Math.max(0, Math.min(1, score)) * 100}%`;
  }
  const [weakest] = Object.entries(dimensions).sort((a, b) => a[1] - b[1])[0];
  $("#weakest").textContent =
    `HDI multiplies the three, so the weakest one (${weakest}) gives the biggest return per point gained.`;
}

function show(result) {
  $("#hdi").textContent = result.hdi.toFixed(3);
  $("#tier").textContent = `${result.tier} development`;
  const [low, high] = result.interval;
  $("#band").setAttribute("x", x(low));
  $("#band").setAttribute("width", x(high) - x(low));
  for (const end of ["x1", "x2"]) $("#marker").setAttribute(end, x(result.hdi));
  $("#interval").textContent =
    `${Math.round(result.confidence * 100)}% interval: ${low.toFixed(3)} to ${high.toFixed(3)}` +
    (result.extrapolating.length ? `. Outside the data seen: ${result.extrapolating.join(", ")}` : "");
  showDimensions(result.dimensions);
}

function showErrors(fields) {
  for (const input of form.querySelectorAll("[name]")) {
    const message = input.closest(".field").querySelector(".field-error");
    message.textContent = fields[input.name] ? `This ${fields[input.name]}.`.replace("This required", "This is required") : "";
    message.hidden = !fields[input.name];
    input.setAttribute("aria-invalid", Boolean(fields[input.name]));
  }
}

let latest = 0;
async function predict() {
  const ticket = ++latest;
  const failure = $("#message");
  try {
    const response = await fetch("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(form))),
    });
    const body = await response.json();
    if (ticket !== latest) return; // a newer request is already on its way
    showErrors(body.fields ?? {});
    failure.hidden = response.ok || Boolean(body.fields);
    failure.textContent = body.error ?? "";
    $("#result").classList.toggle("stale", !response.ok);
    if (response.ok) show(body);
  } catch {
    if (ticket !== latest) return;
    failure.hidden = false;
    $("#result").classList.add("stale");
    failure.textContent = "The server did not answer. Check that it is running, then change a value to retry.";
  }
}

let timer;
const schedule = () => { clearTimeout(timer); timer = setTimeout(predict, 60); };
const press = (chosen) => {
  for (const button of form.querySelectorAll("[data-preset]")) {
    button.setAttribute("aria-pressed", button === chosen);
  }
};

form.addEventListener("submit", (event) => event.preventDefault());
form.addEventListener("input", ({ target }) => {
  if (target.dataset.for) document.getElementById(target.dataset.for).value = target.value;
  else {
    const slider = form.querySelector(`[data-for="${target.id}"]`);
    if (slider) slider.value = target.value;
  }
  press(null);
  schedule();
});
form.addEventListener("click", ({ target }) => {
  if (!target.dataset.preset) return;
  for (const [name, value] of Object.entries(JSON.parse(target.dataset.preset))) {
    const input = [...form.elements].find((element) => element.name === name);
    if (!input) continue;
    input.value = value;
    const slider = form.querySelector(`[data-for="${input.id}"]`);
    if (slider) slider.value = value;
  }
  press(target);
  schedule();
});

drawScale();
predict();
