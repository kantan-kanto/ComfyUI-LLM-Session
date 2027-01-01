import { app } from "../../scripts/app.js";

// Draws the settings of "LLM Session Config (Simple)" from the JSON text in its
// config_json widget. Only config_json is saved: every other widget here is
// rebuilt from it, so adding or removing a setting cannot shift saved values.

const NODE_TYPE = "LLMSessionSimpleConfigNode";
const CONFIG_WIDGET = "config_json";
const GENERAL = "general";
const HIDDEN_GENERAL_KEYS = new Set(["schema_version"]);
const NULL_CHOICE = "null";
const COLLAPSED_PROPERTY = "llm_session_collapsed";
const FILE_PROPERTY = "llm_session_file";
const LOADED_VALUES_PROPERTY = "llm_session_loaded_values";
// Labels have one text color, so the field mark is an emoji that brings its own.
const CHANGED_MARK = "🟠";
const GROUP_CHANGED_MARK = "●";
const CHANGED_COLOR = "#e8a33d";
const GROUP_HEADER_MARGIN = 15;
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

function refreshLabels(node) {
  for (const widget of node.__llmSessionWidgets) {
    widget.__llmSessionRefreshLabel();
  }
  node.setDirtyCanvas?.(true, true);
}

// ---------------------------------------------------------------------------
// Widgets
// ---------------------------------------------------------------------------

function track(node, widget, label, changed = () => false) {
  widget.__llmSessionRefreshLabel = () => {
    const isMarked = changed();
    const text = `${isMarked ? `${CHANGED_MARK} ` : ""}${label}${
      widget.__llmSessionInvalid ? " (invalid JSON, not applied)" : ""
    }`;
    if (widget.label !== text) {
      widget.label = text;
      widget.triggerDraw?.();
    }
    // Multi-line boxes show no label in the classic node view.
    if (widget.element) {
      widget.element.style.borderLeft = isMarked ? `3px solid ${CHANGED_COLOR}` : "";
      widget.element.style.outline = widget.__llmSessionInvalid ? "1px solid red" : "";
    }
  };
  widget.__llmSessionRefreshLabel();
  widget.serialize = false;
  widget.options = widget.options ?? {};
  widget.options.serialize = false;
  node.__llmSessionWidgets.push(widget);
  return widget;
}

// The frontend keeps widget state by name, so a redrawn widget with a used name
// would show the old value. A name is therefore used for one drawing only.
function widgetName(node, name) {
  return `${name}#${node.__llmSessionDrawing}`;
}

function onEdit(widget, apply) {
  const original = widget.callback;
  widget.callback = function (...args) {
    const result = original?.apply(this, args);
    apply(widget.value);
    return result;
  };
}

function addButton(node, name, label, action) {
  return track(node, node.addWidget("button", widgetName(node, name), null, action), label);
}

// A group name as plain left-aligned text; a button widget would center it in a box.
function addGroupHeader(node, group, collapsed, action) {
  const text = `${collapsed ? "▶" : "▼"} ${group.name}`;
  const widget = node.addCustomWidget({
    type: "llm_session_group",
    name: widgetName(node, `${group.name}/`),
    value: null,
    options: {},
    draw(ctx, _node, _width, y, height) {
      ctx.save();
      ctx.fillStyle = globalThis.LiteGraph?.WIDGET_TEXT_COLOR ?? "#ddd";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(text, GROUP_HEADER_MARGIN, y + height / 2);
      if (Object.keys(changedValues(node, group.name)).length) {
        const textWidth = ctx.measureText(text).width;
        ctx.fillStyle = CHANGED_COLOR;
        ctx.fillText(GROUP_CHANGED_MARK, GROUP_HEADER_MARGIN + textWidth + 8, y + height / 2);
      }
      ctx.restore();
    },
    mouse(event) {
      if (event.type !== "pointerdown" && event.type !== "mousedown") {
        return false;
      }
      action();
      return true;
    },
  });
  track(node, widget, text);
  // The mark is drawn after the name, so the label stays the same when it changes.
  const refresh = widget.__llmSessionRefreshLabel;
  widget.__llmSessionRefreshLabel = () => {
    refresh();
    widget.triggerDraw?.();
  };
  return widget;
}

function comfyWidget(node, type, name, options, value) {
  const { widget } = app.widgets[type](node, name, [type, options], app);
  widget.value = value;
  return widget;
}

function addNumberWidget(node, name, field, value) {
  const isInt = field.type === "int";
  const options = { default: value, step: field.step ?? (isInt ? 1 : 0.01) };
  // A loaded value outside the editing range widens it instead of being changed.
  options.min = Math.min(field.min ?? -Number.MAX_SAFE_INTEGER, value);
  options.max = Math.max(field.max ?? Number.MAX_SAFE_INTEGER, value);
  if (field.slider) {
    options.display = "slider";
  }
  return comfyWidget(node, isInt ? "INT" : "FLOAT", name, options, value);
}

function addChoiceWidget(node, name, field, value, apply) {
  const values = field.choices.map((choice) => [String(choice), choice]);
  if (field.nullable) {
    values.unshift([NULL_CHOICE, null]);
  }
  if (!values.some(([, choice]) => choice === value)) {
    values.push([JSON.stringify(value), value]);
  }
  const selected = values.find(([, choice]) => choice === value)[0];
  const byLabel = new Map(values);
  const widget = node.addWidget("combo", name, selected, null, {
    values: [...byLabel.keys()],
  });
  onEdit(widget, (label) => apply(byLabel.get(label)));
  return widget;
}

function addJsonWidget(node, name, field, value, apply) {
  const multiline = Boolean(field.multiline);
  const text = JSON.stringify(value, null, multiline ? 2 : 0);
  const widget = comfyWidget(node, "STRING", name, { default: text, multiline }, text);
  onEdit(widget, (edited) => {
    let parsed;
    let valid = true;
    try {
      parsed = JSON.parse(edited);
    } catch {
      // Expected while typing; the label and outline below show it.
      valid = false;
    }
    widget.__llmSessionInvalid = !valid;
    if (valid) {
      apply(parsed);
    }
    refreshLabels(node);
  });
  return widget;
}

// Each adapter is a file list and a scale slider; the last list adds an adapter.
function addLoraWidgets(node, name, field, value, loaded, apply) {
  const entries = value ?? [];
  const pathKey = (path) => path.trim().replaceAll("\\", "/").toLowerCase();
  const used = new Set(entries.map((entry) => pathKey(entry.path)));
  const unused = node.__llmSessionSchema.lora_files.filter((file) => !used.has(pathKey(file)));
  const loadedEntries = Array.isArray(loaded) ? loaded.filter(isLoraEntry) : [];
  const loadedEntry = (entry) =>
    loadedEntries.find((other) => pathKey(other.path) === pathKey(entry.path));
  const scaleOf = (entry) => entry.scale ?? field.default;
  const redraw = (edited) => {
    apply(edited);
    setTimeout(() => render(node), 0);
  };

  entries.forEach((entry, index) => {
    const number = index + 1;
    const combo = node.addWidget(
      "combo",
      widgetName(node, `${name}/${number}/path`),
      entry.path,
      null,
      { values: [entry.path, ...unused, LORA_REMOVE] },
    );
    onEdit(combo, (path) => {
      if (path === LORA_REMOVE) {
        redraw(entries.filter((other) => other !== entry));
      } else if (path !== entry.path) {
        redraw(entries.map((other) => (other === entry ? { ...entry, path } : other)));
      }
    });
    track(node, combo, `LoRA ${number}`, () => !loadedEntry(entry));

    const scale = addNumberWidget(
      node,
      widgetName(node, `${name}/${number}/scale`),
      { ...field, type: "float", slider: true },
      scaleOf(entry),
    );
    onEdit(scale, (edited) => {
      entry.scale = edited;
      apply(entries);
    });
    track(node, scale, `LoRA ${number} scale`, () => {
      const before = loadedEntry(entry);
      return !before || scaleOf(before) !== scaleOf(entry);
    });
  });

  if (entries.length < field.max_items) {
    const hint = unused.length ? LORA_ADD : LORA_NO_FILES;
    const add = node.addWidget("combo", widgetName(node, `${name}/add`), hint, null, {
      values: [hint, ...unused],
    });
    onEdit(add, (path) => {
      if (path !== hint) {
        redraw([...entries, { path, scale: field.default }]);
      }
    });
    track(node, add, "add LoRA");
  }
}

function addField(node, group, key, save) {
  const value = group.values[key];
  const known = own(group.fields, key);
  const label = known ? key : `${key} (unsupported)`;
  const name = widgetName(node, `${group.name}/${key}`);
  let field = known ?? guessedField(value);
  // Copied because LoRA entries are edited in place.
  const loaded = structuredClone(
    isChanged(node, group.name, key) ? changedValues(node, group.name)[key] : value,
  );
  const changed = () => isChanged(node, group.name, key);
  const apply = (edited) => {
    group.values[key] = edited;
    recordEdit(node, group.name, key, loaded, edited);
    save();
    refreshLabels(node);
  };

  const isNumber = field.type === "int" || field.type === "float";
  if (isNumber && (field.nullable || value === null)) {
    const toggle = comfyWidget(
      node,
      "BOOLEAN",
      widgetName(node, `${group.name}/${key}/set`),
      { label_on: "set", label_off: "null" },
      value !== null,
    );
    onEdit(toggle, (isSet) => {
      apply(isSet ? Math.max(field.min, 0) : null);
      // Wait until the widget that was clicked has finished its own event.
      setTimeout(() => render(node), 0);
    });
    track(node, toggle, label, changed);
    if (value === null) {
      return;
    }
  }

  if (!fieldFitsValue(field, value)) {
    field = { type: "json", multiline: field.type === "loras" };
  }
  if (field.type === "loras") {
    addLoraWidgets(node, `${group.name}/${key}`, field, value, loaded, apply);
    return;
  }
  let widget;
  switch (field.type) {
    case "int":
    case "float":
      widget = addNumberWidget(node, name, field, value);
      onEdit(widget, apply);
      break;
    case "bool":
      widget = comfyWidget(node, "BOOLEAN", name, {}, value);
      onEdit(widget, apply);
      break;
    case "choice":
      widget = addChoiceWidget(node, name, field, value, apply);
      break;
    case "text":
      widget = comfyWidget(
        node,
        "STRING",
        name,
        { default: value, multiline: Boolean(field.multiline), placeholder: label },
        value,
      );
      onEdit(widget, apply);
      break;
    default:
      widget = addJsonWidget(node, name, field, value, apply);
  }
  track(node, widget, label, changed);
}

// ---------------------------------------------------------------------------
// Node
// ---------------------------------------------------------------------------

function isCollapsed(node, group) {
  const saved = own(node.properties?.[COLLAPSED_PROPERTY], group.name);
  return saved ?? true;
}

function removeDrawnWidgets(node) {
  for (const widget of node.__llmSessionWidgets ?? []) {
    if (!node.widgets.includes(widget)) {
      continue;
    }
    if (typeof node.removeWidget === "function") {
      node.removeWidget(widget);
    } else {
      widget.onRemove?.();
      node.widgets.splice(node.widgets.indexOf(widget), 1);
    }
  }
  node.__llmSessionWidgets = [];
}

function render(node, { keepHeight = false } = {}) {
  const source = configWidget(node);
  if (!source) {
    return;
  }
  removeDrawnWidgets(node);
  node.__llmSessionDrawing = (node.__llmSessionDrawing ?? 0) + 1;

  let config = null;
  try {
    config = parseConfig(source.value);
  } catch (error) {
    console.warn("[ComfyUI-LLM-Session] config_json is not a JSON object.", error);
  }
  // Without a readable config, show the raw text so that it can be repaired.
  source.hidden = config !== null;
  source.options.hidden = config !== null;

  const fileName = node.properties?.[FILE_PROPERTY];
  addButton(node, "load_json", fileName ? `Load JSON (${fileName})` : "Load JSON", () =>
    chooseFile(node),
  );
  addButton(node, "export_json", "Export JSON", () => exportFile(node));

  if (config) {
    const save = () => {
      source.value = JSON.stringify(config, null, 2);
    };
    for (const group of configGroups(config, node.__llmSessionSchema)) {
      const collapsed = isCollapsed(node, group);
      addGroupHeader(node, group, collapsed, () => {
        node.properties[COLLAPSED_PROPERTY] = {
          ...node.properties[COLLAPSED_PROPERTY],
          [group.name]: !collapsed,
        };
        setTimeout(() => render(node), 0);
      });
      if (!collapsed) {
        for (const key of group.keys) {
          addField(node, group, key, save);
        }
      }
    }
  }

  const [minWidth, minHeight] = node.computeSize();
  node.setSize([
    Math.max(node.size[0], minWidth),
    keepHeight ? Math.max(node.size[1], minHeight) : minHeight,
  ]);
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
      render(this);
      return result;
    };

    const originalConfigure = prototype.configure;
    prototype.configure = function (...args) {
      const result = originalConfigure?.apply(this, args);
      render(this, { keepHeight: true });
      return result;
    };

    prototype.onDragOver = function (event) {
      return [...(event.dataTransfer?.items ?? [])].some((item) => item.kind === "file");
    };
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
        render(node, { keepHeight: true });
      }
    }
  },
});
