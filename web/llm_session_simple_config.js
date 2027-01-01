import { app } from "../../scripts/app.js";

// Draws the settings of "LLM Session Config" from the JSON text in its
// config_json widget. Only config_json is saved: the settings panel is rebuilt
// from it, so adding or removing a setting cannot shift saved values.

const NODE_TYPE = "LLMSessionConfigNode";
const CONFIG_WIDGET = "config_json";
const GENERAL = "general";
const HIDDEN_GENERAL_KEYS = new Set(["schema_version"]);
const NULL_CHOICE = "null";
const COLLAPSED_PROPERTY = "llm_session_collapsed";
const FILE_PROPERTY = "llm_session_file";
const LOADED_VALUES_PROPERTY = "llm_session_loaded_values";
const STYLE_ID = "llm-session-config-style";
const PANEL_MIN_HEIGHT = 120;
const PANEL_MARGIN = 4;
const INITIAL_SIZE = [400, 480];
const LORA_REMOVE = "(remove)";
const LORA_ADD = "(select a file to add)";
const LORA_NO_FILES = "(no more LoRA files in models/LLM)";
const DEFAULT_FILE_NAME = "simple_config.json";

let configNodePrototype = null;

const isObject = (value) =>
  value !== null && typeof value === "object" && !Array.isArray(value);

const own = (object, key) =>
  object && Object.hasOwn(object, key) ? object[key] : undefined;

function parseConfig(text) {
  const config = JSON.parse(text.replace(/^\ufeff/, ""));
  if (!isObject(config)) {
    throw new Error("The file must contain a JSON object.");
  }
  return config;
}

function showError(summary, error) {
  const detail = error?.message ?? String(error);
  console.error(`[ComfyUI-LLM-Session] ${summary}`, error);
  const toast = app.extensionManager?.toast;
  if (toast?.add) {
    toast.add({ severity: "error", summary, detail, life: 8000 });
  } else {
    alert(`${summary}\n${detail}`);
  }
}

function configWidget(node) {
  return node.widgets?.find((widget) => widget.name === CONFIG_WIDGET);
}

// ---------------------------------------------------------------------------
// Groups and fields
// ---------------------------------------------------------------------------

// The JSON structure decides the groups: top-level values are "general" and
// every other group is a top-level object shown under its own key.
function configGroups(config, schema) {
  const general = { name: GENERAL, values: config, keys: [], fields: schema.general };
  const groups = [general];
  for (const [key, value] of Object.entries(config)) {
    if (HIDDEN_GENERAL_KEYS.has(key)) {
      continue;
    }
    if (!isObject(value) || own(schema.general, key)) {
      general.keys.push(key);
      continue;
    }
    groups.push({
      name: key,
      values: value,
      keys: Object.keys(value),
      fields: { ...own(schema.sections, key), ...(schema.families.includes(key) ? schema.common_family : {}) },
    });
  }
  return groups;
}

function guessedField(value) {
  if (typeof value === "boolean") {
    return { type: "bool" };
  }
  if (typeof value === "number") {
    return { type: Number.isInteger(value) ? "int" : "float" };
  }
  if (typeof value === "string") {
    return { type: "text", multiline: value.includes("\n") };
  }
  return { type: "json" };
}

function isLoraEntry(entry) {
  return (
    isObject(entry) &&
    typeof entry.path === "string" &&
    (entry.scale == null || typeof entry.scale === "number")
  );
}

// A value of another type than the table expects is still shown, as JSON text.
function fieldFitsValue(field, value) {
  switch (field.type) {
    case "int":
      return Number.isInteger(value);
    case "float":
      return typeof value === "number";
    case "bool":
      return typeof value === "boolean";
    case "text":
      return typeof value === "string";
    case "loras":
      return value === null || (Array.isArray(value) && value.every(isLoraEntry));
    default:
      return true;
  }
}

// ---------------------------------------------------------------------------
// Changed values
// ---------------------------------------------------------------------------

const sameValue = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// Only changed settings are recorded, as {group: {key: value in the loaded JSON}}.
function changedValues(node, groupName) {
  return own(node.properties?.[LOADED_VALUES_PROPERTY], groupName) ?? {};
}

function isChanged(node, groupName, key) {
  return Object.hasOwn(changedValues(node, groupName), key);
}

function recordEdit(node, groupName, key, loaded, edited) {
  const { [key]: _previous, ...changed } = changedValues(node, groupName);
  if (!sameValue(loaded, edited)) {
    changed[key] = loaded;
  }
  node.properties[LOADED_VALUES_PROPERTY] = {
    ...node.properties[LOADED_VALUES_PROPERTY],
    [groupName]: changed,
  };
}

// ---------------------------------------------------------------------------
// Panel
// ---------------------------------------------------------------------------

// Plain HTML controls in one scrolling panel, so the node can have any size. The
// two looks follow the widgets of the classic node view and of Nodes 2.0.
const PANEL_STYLE = `
.llm-session-config {
  box-sizing: border-box; width: 100%; height: 100%; min-height: ${PANEL_MIN_HEIGHT}px;
  contain: size; overflow: hidden auto; scrollbar-gutter: stable; outline: none;
  color: var(--llm-text); font: 12px/18px Inter, Arial, sans-serif; pointer-events: auto;
}
.llm-session-config::-webkit-scrollbar { width: 6px; }
.llm-session-config::-webkit-scrollbar-thumb { border-radius: 3px; background: #777; }
@supports not selector(::-webkit-scrollbar) {
  .llm-session-config { scrollbar-width: thin; }
}
.llm-session-config * { box-sizing: border-box; font: inherit; }
.llm-session-config :is(button, input, select, textarea) {
  appearance: none; min-width: 0; margin: 0; padding: 0; border: 0; border-radius: 0;
  outline: none; background: none; color: var(--llm-text);
}
.llm-session-config input[type="number"]::-webkit-inner-spin-button { display: none; }
.llm-session-config input[type="number"] { appearance: textfield; }
.llm-session-config option { background: var(--comfy-input-bg, #222); color: var(--input-text, #ddd); }
.llm-session-config .group { display: block; width: 100%; text-align: left; cursor: pointer; }
/* One shape for both states: the characters for these triangles differ in size. */
.llm-session-config .group::before {
  content: ""; display: inline-block; width: 10px; height: 10px; margin-right: 5px;
  background: var(--llm-text); clip-path: polygon(0 0, 100% 50%, 0 100%);
}
.llm-session-config .group[aria-expanded="true"]::before { transform: rotate(90deg); }
.llm-session-config .row { position: relative; }
.llm-session-config .name, .llm-session-config .shown {
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.llm-session-config .name { color: var(--llm-dim); }
.llm-session-config .changed::before, .llm-session-config .group .changed::after {
  display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: #e8a33d;
}
.llm-session-config .name.changed::before { content: ""; margin-right: 6px; }
.llm-session-config .group .changed::after { content: ""; margin-left: 8px; }
.llm-session-config button.step { flex: none; cursor: pointer; }
.llm-session-config button.step::before { content: ""; display: block; margin: auto; }
.llm-session-config button.step:disabled { cursor: default; }
.llm-session-config input[type="checkbox"] { flex: none; cursor: pointer; }
.llm-session-config .invalid { outline: 1px solid red !important; }
.llm-session-config textarea {
  display: block; width: 100%; height: 60px; resize: vertical;
  font: var(--comfy-textarea-font-size, 10px)/normal monospace;
}

/* Classic node view: one 20px pill or bar per setting, 4px apart. */
.llm-session-config.classic { padding: 0 5px 4px 11px; }
.classic .group { height: 20px; margin-bottom: 4px; }
.classic .row {
  display: flex; align-items: center; height: 20px; margin-bottom: 4px; overflow: hidden;
  border: 1px solid var(--llm-line); border-radius: 10px; background: var(--llm-box);
}
.classic .control { display: contents; }
.classic .name { order: 1; flex: 0 1 auto; padding-left: 14px; }
.classic .step { order: 0; width: 19px; height: 18px; }
.classic .step.inc { order: 4; }
.classic .step::before {
  width: 10px; height: 10px; background: var(--llm-text); clip-path: polygon(0 0, 100% 50%, 0 100%);
}
.classic .step.dec::before { margin: 0 0 0 5px; transform: scaleX(-1); }
.classic .step.inc::before { margin: 0 5px 0 4px; }
.classic .step:disabled::before { background: var(--llm-off); }
.classic .stepped .name { padding-left: 0; }
.classic .control > :is(input[type="number"], input[type="text"]), .classic .choice .shown {
  order: 3; flex: 1 1 40px; padding: 0 14px 0 8px; text-align: right;
}
.classic .stepped .control > :is(input[type="number"], .shown) { padding-right: 15px; }
.classic .row.number { cursor: ew-resize; }
.classic .row.number input[type="number"]:not(:focus) { pointer-events: none; }
.classic input[type="checkbox"] { order: 5; width: 13px; height: 13px; margin-right: 8px; border-radius: 50%; background: #333; }
.classic input[type="checkbox"]:checked { background: #89a; }
.classic .toggle { cursor: pointer; }
.classic .toggle .shown { order: 3; flex: 1; padding-right: 3px; text-align: right; color: var(--llm-dim); }
.classic .toggle:has(:checked) .shown { color: var(--llm-text); }
.classic .nullable .control > :is(input[type="number"], input[type="text"]) { padding-right: 6px; }
.classic .nullable .step.inc { margin-right: 2px; }
/* Invisible, but browsers indent the open list by the padding of the select. */
.classic .choice select { position: absolute; inset: 0 19px; padding: 0 12px; opacity: 0; cursor: pointer; }
/* The name and value line up with those of the number rows, which have arrows. */
.classic .slider { border-radius: 0; }
.classic .slider .name { padding-left: 19px; color: var(--llm-text); }
.classic .slider :is(.name, .shown) { z-index: 1; pointer-events: none; }
.classic .slider .control > :is(.shown, input[type="number"]) {
  order: 3; flex: 1 0 auto; padding: 0 34px 0 8px; text-align: right;
}
.classic .slider .control > input[type="number"] { flex: 1 1 100px; width: 0; }
.classic .slider.nullable .control > :is(.shown, input[type="number"]) { padding-right: 48px; }
.classic .slider input[type="range"] {
  position: absolute; inset: 0; width: 100%; height: 100%; cursor: ew-resize;
  background: linear-gradient(to right, var(--llm-bar) var(--fill), transparent var(--fill));
}
.classic .slider.nullable input[type="range"] { width: calc(100% - 28px); }
.classic .slider.nullable input[type="checkbox"] { position: absolute; right: 0; }
.classic .slider input[type="range"]::-webkit-slider-thumb { appearance: none; width: 1px; height: 18px; }
.classic .slider input[type="range"]::-moz-range-thumb { width: 1px; height: 18px; border: 0; opacity: 0; }
.classic .slider:not(.editing) input[type="number"] { display: none; }
.classic .slider.editing :is(.shown, input[type="range"]) { display: none; }
.classic .row.tall { display: block; height: auto; overflow: visible; border: 0; border-radius: 0; background: none; }
.classic .tall .name { padding: 0; }
.classic .tall textarea { padding: 2px; background: var(--comfy-input-bg, #222); }

/* Nodes 2.0: a name column and a rounded box column. */
.llm-session-config.nodes2 { padding: 0 2px 4px 0; }
.nodes2 .group { height: 24px; margin-bottom: 4px; padding-left: 3px; }
.nodes2 .row {
  display: grid; grid-template-columns: minmax(0, 168fr) minmax(0, 220fr);
  align-items: center; gap: 8px; min-height: 24px; margin-bottom: 4px;
}
.nodes2 .control {
  display: flex; align-items: center; height: 24px; overflow: hidden;
  border-radius: 6px; background: var(--llm-box);
}
.nodes2 .slider .control, .nodes2 .text .control { height: 28px; }
.nodes2 .toggle .control { justify-content: flex-end; background: none; }
.nodes2 .toggle .shown, .nodes2 .slider .shown, .nodes2 .choice .shown { display: none; }
.nodes2 .step { width: 24px; height: 24px; }
.nodes2 .step::before {
  width: 11px; height: 11px;
  background: linear-gradient(var(--llm-dim-icon), var(--llm-dim-icon)) center / 11px 1px no-repeat;
}
.nodes2 .step.inc::before {
  background: linear-gradient(var(--llm-dim-icon), var(--llm-dim-icon)) center / 11px 1px no-repeat,
    linear-gradient(var(--llm-dim-icon), var(--llm-dim-icon)) center / 1px 11px no-repeat;
}
.nodes2 .step:disabled { opacity: 0.4; }
.nodes2 .choice .step { display: none; }
.nodes2 .control > :is(input[type="number"], input[type="text"], select) { flex: 1; height: 100%; padding: 0 4px; }
.nodes2 .control > :is(input[type="text"], select) { padding: 0 12px; }
.nodes2 .choice .control::after {
  content: ""; flex: none; width: 6px; height: 6px; margin: -3px 10px 0 -16px; pointer-events: none;
  border: solid var(--llm-dim-icon); border-width: 0 1px 1px 0; transform: rotate(45deg);
}
.nodes2 .slider input[type="range"] {
  flex: 1 1 0; height: 14px; margin-left: 12px; cursor: pointer;
  background: linear-gradient(to right, var(--llm-dim-icon) var(--fill), var(--llm-track) var(--fill)) center / 100% 2px no-repeat;
}
.nodes2 .slider input[type="range"]::-webkit-slider-thumb {
  appearance: none; width: 14px; height: 14px; border-radius: 50%; background: var(--llm-dim-icon);
}
.nodes2 .slider input[type="range"]::-moz-range-thumb { width: 14px; height: 14px; border: 0; background: var(--llm-dim-icon); }
.nodes2 .slider input[type="number"] { flex: 0 1 76px; text-align: center; font-size: 14px; }
.nodes2 input[type="checkbox"] {
  width: 40px; height: 24px; border-radius: 12px;
  background: radial-gradient(circle at 12px 50%, var(--llm-dim-icon) 8px, transparent 8.5px) var(--llm-track);
}
.nodes2 input[type="checkbox"]:checked {
  background: radial-gradient(circle at 28px 50%, var(--llm-knob) 8px, transparent 8.5px) #60a5fa;
}
.nodes2 .nullable input[type="checkbox"] {
  order: -1; width: 24px; height: 14px; margin-left: 8px; border-radius: 7px;
  background: radial-gradient(circle at 7px 50%, var(--llm-dim-icon) 4.5px, transparent 5px) var(--llm-track);
}
.nodes2 .nullable input[type="checkbox"]:checked {
  background: radial-gradient(circle at 17px 50%, var(--llm-knob) 4.5px, transparent 5px) #60a5fa;
}
.nodes2 .row.tall { display: block; padding: 6px 12px; border-radius: 6px; background: var(--llm-box); }
.nodes2 .tall .name { font-size: 10px; line-height: 14px; }
.nodes2 .tall .control { display: block; height: auto; border-radius: 0; background: none; }
`;

function element(tag, properties = {}, ...children) {
  const created = Object.assign(document.createElement(tag), properties);
  created.append(...children);
  return created;
}

// Undo and the "unsaved" mark of the workflow depend on the frontend noticing the edit.
function noteWorkflowChange() {
  const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
  (tracker?.captureCanvasState ?? tracker?.checkState)?.call(tracker);
}

const isNodes2 = () => Boolean(globalThis.LiteGraph?.vueNodesMode);

const CLASSIC_COLORS = {
  text: "WIDGET_TEXT_COLOR",
  dim: "WIDGET_SECONDARY_TEXT_COLOR",
  box: "WIDGET_BGCOLOR",
  line: "WIDGET_OUTLINE_COLOR",
  off: "WIDGET_DISABLED_TEXT_COLOR",
};

const classicTheme = () =>
  Object.values(CLASSIC_COLORS).map((key) => globalThis.LiteGraph?.[key]).join();

// The names lie on the slider bar, and the standard bar color is too dark for dark text.
function sliderBarColor() {
  const context = document.createElement("canvas").getContext("2d");
  context.fillStyle = globalThis.LiteGraph?.WIDGET_TEXT_COLOR ?? "#ddd";
  // The canvas turns any opaque CSS color into #rrggbb.
  const channels = context.fillStyle.match(/[0-9a-f]{2}/gi) ?? [];
  const sum = channels.slice(0, 3).reduce((total, hex) => total + parseInt(hex, 16), 0);
  return sum < 3 * 128 ? "#a9b8c6" : "#678";
}

function applyLook(panel) {
  panel.__llmSessionTheme = classicTheme();
  const colors = isNodes2()
    ? {
        text: "var(--component-node-foreground, #fff)",
        dim: "var(--node-component-slot-text, #a0a0a0)",
        box: "var(--component-node-widget-background, #313235)",
        "dim-icon": "var(--component-node-foreground-secondary, #8a8a8a)",
        track: "var(--component-node-border, #55565e)",
        knob: "var(--base-background, #171718)",
      }
    : Object.fromEntries(
        Object.entries(CLASSIC_COLORS).map(([name, key]) => [name, globalThis.LiteGraph?.[key]]),
      );
  colors.bar = sliderBarColor();
  for (const [name, color] of Object.entries(colors)) {
    panel.style.setProperty(`--llm-${name}`, color);
  }
  panel.classList.toggle("nodes2", isNodes2());
  panel.classList.toggle("classic", !isNodes2());
}

function createPanel(node) {
  if (!document.getElementById(STYLE_ID)) {
    document.head.append(element("style", { id: STYLE_ID, textContent: PANEL_STYLE }));
  }
  const panel = element("div", { className: "llm-session-config", tabIndex: -1 });
  panel.addEventListener("change", noteWorkflowChange);
  // Nodes 2.0 gives the wheel to an element with this attribute only while the
  // focus is inside it. Take the focus on hover, unless something else is in use.
  panel.dataset.captureWheel = "true";
  panel.addEventListener("pointerenter", () => {
    const active = document.activeElement;
    if (isNodes2() && (!active || active === document.body || active === app.canvas.canvas)) {
      panel.focus({ preventScroll: true });
    }
  });
  panel.addEventListener("pointerleave", () => {
    if (document.activeElement === panel) {
      panel.blur();
    }
  });
  // In the classic node view the panel gets every wheel event; Ctrl+wheel zooms.
  panel.addEventListener("wheel", (event) => {
    if (event.ctrlKey && !isNodes2()) {
      event.preventDefault();
      app.canvas.processMouseWheel(event);
    }
  }, { passive: false });
  panel.addEventListener("pointerdown", (event) => {
    if (event.button === 0) {
      event.stopPropagation();
    }
  });
  panel.addEventListener("dragover", (event) => {
    if (hasDraggedFile(event)) {
      event.preventDefault();
      event.stopPropagation();
    }
  });
  panel.addEventListener("drop", (event) => {
    if (node.onDragDrop(event)) {
      event.preventDefault();
      event.stopPropagation();
    }
  });
  return panel;
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

// kind is the CSS class that gives the row its look: number, slider, toggle, choice, text or tall.
function addRow(view, kind, label, controls, { changed = () => false, loaded } = {}) {
  const name = element("div", { className: "name", textContent: label });
  const control = element("div", { className: "control" }, ...controls);
  // A label passes a click anywhere on a switch row to its check box.
  const row = element(kind === "toggle" ? "label" : "div", { className: `row ${kind}` }, name, control);
  view.panel.append(row);
  view.marks.push(() => {
    const isMarked = changed();
    name.classList.toggle("changed", isMarked);
    row.title = isMarked && loaded !== undefined
      ? `${label}\nLoaded value: ${JSON.stringify(loaded).slice(0, 300)}`
      : label;
  });
  return row;
}

function stepButton(direction, label, action) {
  const button = element("button", { type: "button", className: `step ${direction}` });
  button.setAttribute("aria-label", label);
  button.addEventListener("click", action);
  return button;
}

const notifyChange = (input) => input.dispatchEvent(new Event("change", { bubbles: true }));

function addNumberRow(view, label, field, value, apply, options, extraControls = []) {
  const isInt = field.type === "int";
  // A loaded value outside the editing range widens it instead of being changed.
  const min = Math.min(field.min ?? -Number.MAX_SAFE_INTEGER, value);
  const max = Math.max(field.max ?? Number.MAX_SAFE_INTEGER, value);
  const step = field.step ?? (isInt ? 1 : 0.01);
  const shownDecimals = Math.max(0, -Math.floor(Math.log10(step)));
  let current = value;

  const box = element("input", { type: "number", min, max, step: "any" });
  const range = field.slider ? element("input", { type: "range", min, max, step }) : null;
  const text = element("span", { className: "shown" });
  const dec = stepButton("dec", `Decrease ${label}`, () => stepBy(-1));
  const inc = stepButton("inc", `Increase ${label}`, () => stepBy(1));

  const show = (source) => {
    const decimals = String(current).split(".")[1]?.length ?? 0;
    const shown = range ? current.toFixed(Math.max(shownDecimals, decimals)) : String(current);
    if (source !== box) {
      box.value = shown;
    }
    if (range) {
      if (source !== range) {
        range.value = current;
      }
      range.style.setProperty("--fill", `${((current - min) / (max - min || 1)) * 100}%`);
    }
    text.textContent = shown;
    dec.disabled = current <= min;
    inc.disabled = current >= max;
  };
  const set = (wanted, source) => {
    // Ten decimals remove the error of repeated floating-point steps.
    const rounded = isInt ? Math.round(wanted) : Number(wanted.toFixed(10));
    const settled = Math.min(max, Math.max(min, rounded));
    if (settled !== current) {
      current = settled;
      apply(current);
    }
    show(source);
  };
  const stepBy = (count) => {
    set(current + count * step);
    notifyChange(box);
  };
  const typed = () => (box.value === "" ? NaN : Number(box.value));
  box.addEventListener("input", () => {
    const number = typed();
    if (number >= min && number <= max && (!isInt || Number.isInteger(number))) {
      set(number, box);
    }
  });
  // Typing may pass through unusable text; leaving the box settles on a usable value.
  box.addEventListener("change", () => set(Number.isFinite(typed()) ? typed() : current));
  box.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      box.blur();
    }
  });

  show(null);
  const controls = range ? [range, text, box] : [dec, box, inc];
  const row = addRow(
    view, range ? "slider" : "number stepped", label, [...extraControls, ...controls], options,
  );
  if (range) {
    addSliderEditing(row, range, box, () => current, set);
  } else {
    addNumberDragging(row, box, step, () => current, set);
  }
  return row;
}

// Classic view: the bar shows its value as text, and a double click lets you type it.
function addSliderEditing(row, range, box, current, set) {
  let pressedAt = -Infinity;
  let beforePress = current();
  range.addEventListener("pointerdown", (event) => {
    if (event.timeStamp - pressedAt > 500) {
      beforePress = current();
    }
    pressedAt = event.timeStamp;
  });
  range.addEventListener("input", () => set(Number(range.value), range));
  range.addEventListener("dblclick", () => {
    if (isNodes2()) {
      return;
    }
    // The clicks themselves moved the slider.
    set(beforePress);
    row.classList.add("editing");
    box.focus();
    box.select();
  });
  box.addEventListener("blur", () => row.classList.remove("editing"));
}

// Classic view: dragging sideways changes the number by one step per pixel, a click edits it.
function addNumberDragging(row, box, step, current, set) {
  row.addEventListener("pointerdown", (down) => {
    if (
      isNodes2() || down.button !== 0 || document.activeElement === box ||
      down.target.closest("button, input[type=checkbox]")
    ) {
      return;
    }
    down.preventDefault();
    const start = current();
    let isDragging = false;
    row.setPointerCapture(down.pointerId);
    const move = (event) => {
      const distance = (event.clientX - down.clientX) / (app.canvas?.ds?.scale || 1);
      isDragging ||= Math.abs(distance) >= 3;
      if (isDragging) {
        set(start + Math.round(distance) * step);
      }
    };
    const end = (event) => {
      row.removeEventListener("pointermove", move);
      row.removeEventListener("pointerup", end);
      row.removeEventListener("pointercancel", end);
      if (isDragging) {
        notifyChange(box);
      } else if (event.type === "pointerup") {
        box.focus();
        box.select();
      }
    };
    row.addEventListener("pointermove", move);
    row.addEventListener("pointerup", end);
    row.addEventListener("pointercancel", end);
  });
}

// hasSteps adds the arrows of the classic view; without them only the menu changes the value.
function addSelectRow(view, label, labels, selected, onSelect, options, hasSteps = true) {
  const select = element(
    "select",
    {},
    ...labels.map((text) => element("option", { value: text, textContent: text })),
  );
  select.value = selected;
  const text = element("span", { className: "shown" });
  const stepBy = (count) => {
    select.selectedIndex += count;
    notifyChange(select);
  };
  const dec = stepButton("dec", `Previous ${label}`, () => stepBy(-1));
  const inc = stepButton("inc", `Next ${label}`, () => stepBy(1));
  const show = () => {
    text.textContent = select.value;
    dec.disabled = select.selectedIndex <= 0;
    inc.disabled = select.selectedIndex >= labels.length - 1;
  };
  select.addEventListener("change", () => {
    show();
    onSelect(select.value);
  });
  show();
  const controls = hasSteps ? [dec, select, text, inc] : [select, text];
  addRow(view, hasSteps ? "choice stepped" : "choice", label, controls, options);
}

function addChoiceRow(view, label, field, value, apply, options) {
  const values = field.choices.map((choice) => [String(choice), choice]);
  if (field.nullable) {
    values.unshift([NULL_CHOICE, null]);
  }
  if (!values.some(([, choice]) => choice === value)) {
    values.push([JSON.stringify(value), value]);
  }
  const byLabel = new Map(values);
  const selected = values.find(([, choice]) => choice === value)[0];
  addSelectRow(
    view, label, [...byLabel.keys()], selected, (text) => apply(byLabel.get(text)), options,
  );
}

function checkBox(checked, onToggle) {
  const box = element("input", { type: "checkbox", checked });
  box.addEventListener("change", () => onToggle(box.checked));
  return box;
}

function addToggleRow(view, label, value, apply, options) {
  const text = element("span", { className: "shown", textContent: String(value) });
  const box = checkBox(value, (checked) => {
    text.textContent = String(checked);
    apply(checked);
  });
  addRow(view, "toggle", label, [text, box], options);
}

function textControl(multiline, value, onInput) {
  const box = element(multiline ? "textarea" : "input", { value, spellcheck: false });
  if (!multiline) {
    box.type = "text";
  }
  box.addEventListener("input", () => onInput(box.value, box));
  return box;
}

function jsonControl(multiline, value, apply) {
  return textControl(multiline, JSON.stringify(value, null, multiline ? 2 : 0), (text, box) => {
    let parsed;
    let valid = true;
    try {
      parsed = JSON.parse(text);
    } catch {
      // Expected while typing; the red outline and the tooltip show it.
      valid = false;
    }
    box.classList.toggle("invalid", !valid);
    box.title = valid ? "" : "Invalid JSON, not applied";
    if (valid) {
      apply(parsed);
    }
  });
}

// Each adapter is a file list and a scale slider; the last list adds an adapter.
function addLoraRows(view, field, value, loaded, apply) {
  const entries = value ?? [];
  const pathKey = (path) => path.trim().replaceAll("\\", "/").toLowerCase();
  const used = new Set(entries.map((entry) => pathKey(entry.path)));
  const unused = view.schema.lora_files.filter((file) => !used.has(pathKey(file)));
  const loadedEntries = Array.isArray(loaded) ? loaded.filter(isLoraEntry) : [];
  const loadedEntry = (entry) =>
    loadedEntries.find((other) => pathKey(other.path) === pathKey(entry.path));
  const scaleOf = (entry) => entry.scale ?? field.default;
  const redraw = (edited) => {
    apply(edited);
    render(view.node);
  };

  entries.forEach((entry, index) => {
    // No arrows here: a stray click on one would swap or remove the adapter.
    addSelectRow(
      view,
      `LoRA ${index + 1}`,
      [entry.path, ...unused, LORA_REMOVE],
      entry.path,
      (path) =>
        redraw(
          path === LORA_REMOVE
            ? entries.filter((other) => other !== entry)
            : entries.map((other) => (other === entry ? { ...entry, path } : other)),
        ),
      { changed: () => !loadedEntry(entry) },
      false,
    );
    addNumberRow(
      view,
      `LoRA ${index + 1} scale`,
      { ...field, type: "float", slider: true },
      scaleOf(entry),
      (edited) => {
        entry.scale = edited;
        apply(entries);
      },
      {
        changed: () => {
          const before = loadedEntry(entry);
          return !before || scaleOf(before) !== scaleOf(entry);
        },
      },
    );
  });

  if (entries.length < field.max_items) {
    const hint = unused.length ? LORA_ADD : LORA_NO_FILES;
    const add = (path) => {
      if (path !== hint) {
        redraw([...entries, { path, scale: field.default }]);
      }
    };
    addSelectRow(view, "add LoRA", [hint, ...unused], hint, add, {}, false);
  }
}

function addField(view, group, key) {
  const { node } = view;
  const value = group.values[key];
  const known = own(group.fields, key);
  const label = known ? key : `${key} (unsupported)`;
  let field = known ?? guessedField(value);
  // Copied because LoRA entries are edited in place.
  const loaded = structuredClone(
    isChanged(node, group.name, key) ? changedValues(node, group.name)[key] : value,
  );
  const options = { changed: () => isChanged(node, group.name, key), loaded };
  const apply = (edited) => {
    group.values[key] = edited;
    recordEdit(node, group.name, key, loaded, edited);
    view.save();
    refreshMarks(view);
  };

  const isNumber = field.type === "int" || field.type === "float";
  if (isNumber && (field.nullable || value === null)) {
    const isSet = checkBox(value !== null, (checked) => {
      apply(checked ? Math.max(field.min ?? 0, 0) : null);
      render(node);
    });
    isSet.title = "Off: null, the default applies";
    let row;
    if (value === null) {
      const box = element("input", { type: "text", value: NULL_CHOICE, disabled: true });
      row = addRow(view, "text", label, [isSet, box], options);
    } else if (fieldFitsValue(field, value)) {
      row = addNumberRow(view, label, field, value, apply, options, [isSet]);
    } else {
      row = addRow(view, "text", label, [isSet, jsonControl(false, value, apply)], options);
    }
    row.classList.add("nullable");
    return;
  }

  if (!fieldFitsValue(field, value)) {
    field = { type: "json", multiline: field.type === "loras" };
  }
  const isTall = Boolean(field.multiline);
  const textKind = isTall ? "tall" : "text";
  switch (field.type) {
    case "int":
    case "float":
      addNumberRow(view, label, field, value, apply, options);
      break;
    case "bool":
      addToggleRow(view, label, value, apply, options);
      break;
    case "choice":
      addChoiceRow(view, label, field, value, apply, options);
      break;
    case "text":
      addRow(view, textKind, label, [textControl(isTall, value, apply)], options);
      break;
    case "loras":
      addLoraRows(view, field, value, loaded, apply);
      break;
    default:
      addRow(view, textKind, label, [jsonControl(isTall, value, apply)], options);
  }
}

function addGroup(view, group) {
  const { node } = view;
  const collapsed = own(node.properties?.[COLLAPSED_PROPERTY], group.name) ?? true;
  const name = element("span", { textContent: group.name });
  const header = element("button", { type: "button", className: "group" }, name);
  header.setAttribute("aria-expanded", String(!collapsed));
  header.addEventListener("click", () => {
    node.properties[COLLAPSED_PROPERTY] = {
      ...node.properties[COLLAPSED_PROPERTY],
      [group.name]: !collapsed,
    };
    render(node);
    noteWorkflowChange();
  });
  view.panel.append(header);
  view.marks.push(() =>
    name.classList.toggle("changed", Object.keys(changedValues(node, group.name)).length > 0),
  );
  if (!collapsed) {
    for (const key of group.keys) {
      addField(view, group, key);
    }
  }
}

function refreshMarks(view) {
  for (const mark of view.marks) {
    mark();
  }
}

// ---------------------------------------------------------------------------
// Node
// ---------------------------------------------------------------------------

function setHidden(widget, hidden) {
  widget.hidden = hidden;
  widget.options = widget.options ?? {};
  widget.options.hidden = hidden;
}

function addWidgets(node) {
  const addButton = (name, label, action) => {
    const button = node.addWidget("button", name, null, action, { serialize: false });
    button.label = label;
    button.serialize = false;
    return button;
  };
  node.__llmSessionLoadButton = addButton("load_json", "Load JSON", () => chooseFile(node));
  addButton("export_json", "Export JSON", () => exportFile(node));
  const panel = node.addDOMWidget("settings", "llm_session_settings", createPanel(node), {
    serialize: false,
    getMinHeight: () => PANEL_MIN_HEIGHT,
    margin: PANEL_MARGIN,
  });
  panel.serialize = false;
  node.__llmSessionPanel = panel;
}

function render(node) {
  const source = configWidget(node);
  const panelWidget = node.__llmSessionPanel;
  if (!source || !panelWidget) {
    return;
  }
  let config = null;
  try {
    config = parseConfig(source.value);
  } catch (error) {
    console.warn("[ComfyUI-LLM-Session] config_json is not a JSON object.", error);
  }
  // Without a readable config, show the raw text so that it can be repaired.
  setHidden(source, config !== null);
  setHidden(panelWidget, config === null);

  const fileName = node.properties?.[FILE_PROPERTY];
  node.__llmSessionLoadButton.label = fileName ? `Load JSON (${fileName})` : "Load JSON";

  const panel = panelWidget.element;
  applyLook(panel);
  const scrollTop = panel.scrollTop;
  panel.replaceChildren();
  if (config) {
    const schema = node.__llmSessionSchema;
    const save = () => {
      source.value = JSON.stringify(config, null, 2);
    };
    const view = { node, panel, schema, save, marks: [] };
    for (const group of configGroups(config, schema)) {
      addGroup(view, group);
    }
    refreshMarks(view);
    panel.scrollTop = scrollTop;
  }
  node.setDirtyCanvas?.(true, true);
}

async function loadFile(node, file) {
  try {
    const text = await file.text();
    configWidget(node).value = JSON.stringify(parseConfig(text), null, 2);
  } catch (error) {
    showError(`Could not load ${file.name}`, error);
    return;
  }
  node.properties[FILE_PROPERTY] = file.name;
  delete node.properties[LOADED_VALUES_PROPERTY];
  render(node);
}

function chooseFile(node) {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".json,application/json";
  input.addEventListener("change", () => {
    if (input.files?.length) {
      loadFile(node, input.files[0]);
    }
  });
  input.click();
}

function exportFile(node) {
  const url = URL.createObjectURL(
    new Blob([`${configWidget(node).value}\n`], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = node.properties?.[FILE_PROPERTY] ?? DEFAULT_FILE_NAME;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

function forEachConfigNode(action) {
  for (const node of app.graph?.nodes ?? []) {
    if (node.comfyClass === NODE_TYPE && node.__llmSessionPanel) {
      action(node);
    }
  }
}

function hasDraggedFile(event) {
  return [...(event.dataTransfer?.items ?? [])].some((item) => item.kind === "file");
}

function droppedJson(event) {
  return [...(event.dataTransfer?.files ?? [])].find((file) =>
    file.name.toLowerCase().endsWith(".json"),
  );
}

app.registerExtension({
  name: "ComfyUI-LLM-Session.SimpleConfig",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_TYPE) {
      return;
    }
    const spec = nodeData.input?.required?.[CONFIG_WIDGET];
    const schema = spec?.[1]?.llm_session_schema;
    if (!schema) {
      console.warn("[ComfyUI-LLM-Session] Config schema is missing; showing plain JSON text.");
      return;
    }
    const prototype = nodeType.prototype;
    prototype.__llmSessionSchema = schema;
    configNodePrototype = prototype;

    const originalOnNodeCreated = prototype.onNodeCreated;
    prototype.onNodeCreated = function (...args) {
      const result = originalOnNodeCreated?.apply(this, args);
      addWidgets(this);
      render(this);
      this.setSize([...INITIAL_SIZE]);
      return result;
    };

    // The classic view draws after every theme change, whose colors are not CSS variables.
    const originalOnDrawForeground = prototype.onDrawForeground;
    prototype.onDrawForeground = function (...args) {
      const panel = this.__llmSessionPanel?.element;
      if (panel && panel.__llmSessionTheme !== classicTheme()) {
        applyLook(panel);
      }
      return originalOnDrawForeground?.apply(this, args);
    };

    const originalConfigure = prototype.configure;
    prototype.configure = function (...args) {
      const result = originalConfigure?.apply(this, args);
      render(this);
      return result;
    };

    prototype.onDragOver = hasDraggedFile;
    prototype.onDragDrop = function (event) {
      const file = droppedJson(event);
      if (!file) {
        return false;
      }
      loadFile(this, file);
      return true;
    };
  },
  // "Refresh node definitions" also picks up LoRA files added since the page loaded.
  refreshComboInNodes(defs) {
    const spec = defs?.[NODE_TYPE]?.input?.required?.[CONFIG_WIDGET];
    const schema = spec?.[1]?.llm_session_schema;
    if (!schema || !configNodePrototype) {
      return;
    }
    configNodePrototype.__llmSessionSchema = schema;
    forEachConfigNode(render);
  },
  setup() {
    // Switching Nodes 2.0 on or off keeps the nodes, so their look is changed here.
    app.ui?.settings?.addEventListener?.("Comfy.VueNodes.Enabled.change", () =>
      setTimeout(() => forEachConfigNode((node) => applyLook(node.__llmSessionPanel.element)), 0),
    );
  },
});
