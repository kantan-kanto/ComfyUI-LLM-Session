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

// Plain HTML controls in one scrolling panel, so the node can have any size.
const PANEL_STYLE = `
.llm-session-config {
  box-sizing: border-box; width: 100%; height: 100%; min-height: ${PANEL_MIN_HEIGHT}px;
  contain: size; overflow: hidden auto; scrollbar-width: thin; padding: 2px 6px 6px;
  outline: none; color: var(--input-text, #ddd); font: 12px/1.4 sans-serif; pointer-events: auto;
}
.llm-session-config * { box-sizing: border-box; font: inherit; }
.llm-session-config .group {
  display: block; width: 100%; padding: 4px 0; border: 0; background: none;
  color: inherit; text-align: left; cursor: pointer;
}
.llm-session-config .row {
  display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 3fr);
  align-items: center; gap: 8px; min-height: 26px; padding: 1px 0 1px 12px;
}
.llm-session-config .row.tall { display: block; padding-bottom: 4px; }
.llm-session-config .name {
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  color: var(--descrip-text, #999);
}
.llm-session-config .changed::after {
  content: ""; display: inline-block; width: 8px; height: 8px; margin-left: 6px;
  border-radius: 50%; background: #e8a33d;
}
.llm-session-config .name.changed::after { margin: 0 6px 0 0; float: left; margin-top: 4px; }
.llm-session-config .control { display: flex; align-items: center; gap: 6px; min-width: 0; }
.llm-session-config input:not([type="checkbox"], [type="range"]),
.llm-session-config select, .llm-session-config textarea {
  flex: 1 1 0; width: 100%; min-width: 0; padding: 2px 6px;
  border: 1px solid var(--border-color, #4e4e4e); border-radius: 4px;
  background: var(--comfy-input-bg, #222); color: var(--input-text, #ddd);
}
.llm-session-config textarea { display: block; height: 84px; resize: vertical; }
.llm-session-config input[type="range"] { flex: 2 1 0; min-width: 0; }
.llm-session-config input[type="checkbox"] { flex: none; margin: 0; }
.llm-session-config .invalid { outline: 1px solid red; }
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

function addRow(view, label, controls, { tall = false, changed = () => false, loaded } = {}) {
  const name = element("div", { className: "name", textContent: label });
  const control = element("div", { className: "control" }, ...controls);
  view.panel.append(element("div", { className: tall ? "row tall" : "row" }, name, control));
  view.marks.push(() => {
    const isMarked = changed();
    name.classList.toggle("changed", isMarked);
    name.title = isMarked && loaded !== undefined
      ? `${label}\nLoaded value: ${JSON.stringify(loaded).slice(0, 300)}`
      : label;
  });
}

function numberControls(field, value, apply) {
  const isInt = field.type === "int";
  // A loaded value outside the editing range widens it instead of being changed.
  const min = Math.min(field.min ?? -Number.MAX_SAFE_INTEGER, value);
  const max = Math.max(field.max ?? Number.MAX_SAFE_INTEGER, value);
  const step = field.step ?? (isInt ? 1 : 0.01);
  let current = value;
  const box = element("input", { type: "number", min, max, step, value });
  const range = field.slider ? element("input", { type: "range", min, max, step }) : null;
  const show = (source) => {
    for (const input of [box, range]) {
      if (input && input !== source) {
        input.value = current;
      }
    }
  };
  const edit = (source) => {
    const typed = source.value === "" ? NaN : Number(source.value);
    if (!Number.isFinite(typed) || typed < min || typed > max || (isInt && !Number.isInteger(typed))) {
      return;
    }
    current = typed;
    show(source);
    apply(current);
  };
  box.addEventListener("input", () => edit(box));
  // Typing may pass through unusable text; leaving the box settles on a usable value.
  box.addEventListener("change", () => {
    const typed = box.value === "" ? NaN : Number(box.value);
    if (Number.isFinite(typed)) {
      const settled = Math.min(max, Math.max(min, isInt ? Math.round(typed) : typed));
      if (settled !== current) {
        current = settled;
        apply(current);
      }
    }
    show(null);
  });
  range?.addEventListener("input", () => edit(range));
  show(null);
  return range ? [range, box] : [box];
}

function selectControl(labels, selected, onSelect) {
  const select = element(
    "select",
    {},
    ...labels.map((label) => element("option", { value: label, textContent: label })),
  );
  select.value = selected;
  select.addEventListener("change", () => onSelect(select.value));
  return select;
}

function choiceControl(field, value, apply) {
  const values = field.choices.map((choice) => [String(choice), choice]);
  if (field.nullable) {
    values.unshift([NULL_CHOICE, null]);
  }
  if (!values.some(([, choice]) => choice === value)) {
    values.push([JSON.stringify(value), value]);
  }
  const byLabel = new Map(values);
  const selected = values.find(([, choice]) => choice === value)[0];
  return selectControl([...byLabel.keys()], selected, (label) => apply(byLabel.get(label)));
}

function textControl(multiline, value, onInput) {
  const box = element(multiline ? "textarea" : "input", { value, spellcheck: false });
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
    const files = selectControl([entry.path, ...unused, LORA_REMOVE], entry.path, (path) =>
      redraw(
        path === LORA_REMOVE
          ? entries.filter((other) => other !== entry)
          : entries.map((other) => (other === entry ? { ...entry, path } : other)),
      ),
    );
    addRow(view, `LoRA ${index + 1}`, [files], { changed: () => !loadedEntry(entry) });

    const scale = numberControls({ ...field, type: "float", slider: true }, scaleOf(entry), (edited) => {
      entry.scale = edited;
      apply(entries);
    });
    addRow(view, `LoRA ${index + 1} scale`, scale, {
      changed: () => {
        const before = loadedEntry(entry);
        return !before || scaleOf(before) !== scaleOf(entry);
      },
    });
  });

  if (entries.length < field.max_items) {
    const hint = unused.length ? LORA_ADD : LORA_NO_FILES;
    const add = selectControl([hint, ...unused], hint, (path) => {
      if (path !== hint) {
        redraw([...entries, { path, scale: field.default }]);
      }
    });
    addRow(view, "add LoRA", [add]);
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
    const isSet = element("input", {
      type: "checkbox",
      checked: value !== null,
      title: "Off: null, the default applies",
    });
    isSet.addEventListener("change", () => {
      apply(isSet.checked ? Math.max(field.min, 0) : null);
      render(node);
    });
    const controls = value === null
      ? [element("input", { value: NULL_CHOICE, disabled: true })]
      : fieldFitsValue(field, value)
        ? numberControls(field, value, apply)
        : [jsonControl(false, value, apply)];
    addRow(view, label, [isSet, ...controls], options);
    return;
  }

  if (!fieldFitsValue(field, value)) {
    field = { type: "json", multiline: field.type === "loras" };
  }
  const tall = Boolean(field.multiline);
  switch (field.type) {
    case "int":
    case "float":
      addRow(view, label, numberControls(field, value, apply), options);
      break;
    case "bool": {
      const box = element("input", { type: "checkbox", checked: value });
      box.addEventListener("change", () => apply(box.checked));
      addRow(view, label, [box], options);
      break;
    }
    case "choice":
      addRow(view, label, [choiceControl(field, value, apply)], options);
      break;
    case "text":
      addRow(view, label, [textControl(tall, value, apply)], { ...options, tall });
      break;
    case "loras":
      addLoraRows(view, field, value, loaded, apply);
      break;
    default:
      addRow(view, label, [jsonControl(tall, value, apply)], { ...options, tall });
  }
}

function addGroup(view, group) {
  const { node } = view;
  const collapsed = own(node.properties?.[COLLAPSED_PROPERTY], group.name) ?? true;
  const name = element("span", { textContent: `${collapsed ? "▶" : "▼"} ${group.name}` });
  const header = element("button", { type: "button", className: "group" }, name);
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
    for (const node of app.graph?.nodes ?? []) {
      if (node.comfyClass === NODE_TYPE) {
        render(node);
      }
    }
  },
});
