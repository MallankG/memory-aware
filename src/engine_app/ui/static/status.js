// Draws one status report. Field names follow contracts/status.py.

import { byId, el, isBlocked, setBlocked, setText, syncList } from "./dom.js";

const UNKNOWN = "unknown";
const MIB = 1024 * 1024;
const FINAL = new Set(["completed", "canceled", "failed", "expired", "rejected"]);

const WORKER = {
  starting: "Starting. It cannot answer yet.",
  loading: "Loading the model. It cannot answer yet.",
  ready: "Ready.",
  constrained: "Slowed down. New requests wait in the queue.",
  critical: "Critically low on memory. New requests are refused.",
  draining: "Stopping. New requests are refused.",
  failed: "Failed. It cannot answer.",
};
const WORKER_NAMES = {
  starting: "Starting",
  loading: "Loading",
  ready: "Ready",
  constrained: "Constrained",
  critical: "Critical",
  draining: "Draining",
  failed: "Failed",
};
const PRESSURE = {
  normal: "Normal.",
  constrained: "Constrained. No new work starts until memory recovers.",
  critical: "Critical. Running requests may be canceled to free memory.",
  unknown: "Unknown. Core readings are missing, so no work runs.",
};
const SOURCES = {
  native: "Reported by the operating system.",
  estimated: "Estimated from memory readings.",
};
const SENSORS = {
  available_memory: "Available memory",
  process_memory: "Memory used by the engine",
  pressure: "Pressure signal",
};
const REQUEST_STATES = {
  validating: "Checking the request",
  prefill: "Reading the prompt",
  decode: "Writing the reply",
  paused: "Paused",
};
const POOLS = {
  unified: "Memory shared by CPU and GPU",
  device: "GPU memory",
  host: "System memory",
  cells: "Cache set aside when the model loaded",
};

/** The gateway answered for a worker that sent nothing. Empty lists then mean "unknown". */
export const hasReport = (report) => report.report_age_s !== null;

const isNumber = (value) => typeof value === "number" && Number.isFinite(value);
const count = (value) => (isNumber(value) ? value.toLocaleString("en-US") : UNKNOWN);
const mib = (value) => (isNumber(value) ? `${count(Math.round(value / MIB))} MiB` : UNKNOWN);
const label = (names, code) => (Object.hasOwn(names, code) ? names[code] : String(code));
const list = (value) => (Array.isArray(value) ? value : []);

function perPool(bytes, none) {
  const entries = Object.entries(bytes ?? {});
  if (entries.length === 0) return none;
  if (entries.length === 1) return mib(entries[0][1]);
  return entries.map(([pool, value]) => `${pool}: ${mib(value)}`).join(", ");
}

function explain(report, code) {
  const text = report.reasons?.[code];
  return typeof text === "string" && text ? text : String(code);
}

/** A cell with a main line and an optional smaller second line. */
function cell(row, title) {
  const node = el("td");
  node.setAttribute("role", "cell");
  node.dataset.label = title;
  if (title.endsWith("(forecast)")) node.className = "forecast";
  const main = el("span", "main");
  const more = el("span", "more");
  node.append(main, more);
  row.append(node);
  return (text, second = "") => {
    setText(main, text);
    setText(more, second);
    more.hidden = second === "";
  };
}

function makeRow(titles) {
  const row = el("tr");
  row.setAttribute("role", "row");
  row.cells_ = titles.map((title) => cell(row, title));
  return row;
}

const fill = (row, values) =>
  values.forEach((value, i) => row.cells_[i](...(Array.isArray(value) ? value : [value])));

export class StatusView {
  #askCancel;
  #inUse;
  /** Notes about cancel attempts by request ID, for as long as the request is listed. */
  #notes = new Map();
  #live = new Map();

  constructor({ askCancel, inUse }) {
    this.#askCancel = askCancel;
    this.#inUse = inUse;
  }

  note(id, text) {
    if (this.#live.has(id)) this.#notes.set(id, text);
    for (const row of document.querySelectorAll("tr[data-key]")) {
      if (row.note_ && row.dataset.key === id) setText(row.note_, text);
    }
  }

  clear() {
    for (const id of ["overview", "pools", "waiting", "active", "groups"]) {
      byId(id).replaceChildren();
    }
    byId("workers-section")?.remove();
    this.#notes.clear();
    this.#live.clear();
  }

  render(report) {
    if (typeof report?.state !== "string") throw new TypeError("not a status report");
    const requests = list(report.requests).filter((r) => !FINAL.has(r.state));
    this.#live = new Map(requests.map((r) => [String(r.id), r]));
    for (const id of this.#notes.keys()) if (!this.#live.has(id)) this.#notes.delete(id);
    const known = hasReport(report);
    for (const [id, text] of [
      ["pools-empty", "No capacity reported yet."],
      ["waiting-empty", "No request is waiting."],
      ["active-empty", "No request is active."],
      ["groups-empty", "No group is active."],
    ]) {
      setText(byId(id), known ? text : "Unknown. The worker has not sent a report.");
    }
    const waiting = requests.filter((r) => r.state === "queued");
    const active = requests.filter((r) => r.state !== "queued");
    this.#overview(report, waiting, active);
    this.#workers(list(report.workers));
    this.#pools(list(report.pools));
    this.#requests("waiting", waiting, report);
    this.#requests("active", active, report);
    this.#groups(list(report.groups));
  }

  #overview(report, waiting, active) {
    const missing = list(report.missing_sensors).map((name) => label(SENSORS, name));
    const known = hasReport(report);
    const total = (found) =>
      known ? `${count(found.length)} ${found.length === 1 ? "request" : "requests"}` : UNKNOWN;
    const reasons = new Map();
    for (const { reason } of waiting) reasons.set(reason, (reasons.get(reason) ?? 0) + 1);
    const why = [...reasons].map(([code, number]) =>
      `${number}: ${code ? explain(report, code) : "No reason reported yet."}`);
    const facts = [
      ["Worker", label(WORKER, report.state), report.state_reason && explain(report, report.state_reason)],
      ["Model", report.model ?? "None loaded"],
      ["Memory pressure", label(PRESSURE, report.pressure), known && label(SOURCES, report.pressure_source)],
      ["Missing sensors", missing.length ? missing.join(", ") : "None",
        missing.length ? "Values from these sensors are unknown." : ""],
      ["Active", total(active)],
      ["Waiting", total(waiting), why.join("\n")],
    ];
    const alarm = {
      Worker: { critical: "bad", failed: "bad", ready: "" }[report.state] ?? "warn",
      "Memory pressure": { critical: "bad", normal: "" }[report.pressure] ?? "warn",
      "Missing sensors": missing.length ? "warn" : "",
    };
    syncList(byId("overview"), facts, {
      key: ([name]) => name,
      create: ([name]) => {
        const node = el("div");
        node.append(el("dt", "", name), el("dd", "main"), el("dd", "more"));
        return node;
      },
      update: (node, [name, main, more]) => {
        node.className = alarm[name] ?? "";
        setText(node.children[1], main);
        setText(node.children[2], more || "");
        node.children[2].hidden = !more;
      },
      retire: () => {},
    });
  }

  /** Only a service with several models lists its workers. The overview covers a single one. */
  #workers(workers) {
    if (workers.length === 0) {
      byId("workers-section")?.remove();
      return;
    }
    if (byId("workers-section") === null) {
      byId("overview").closest("section").after(createWorkers());
    }
    syncList(byId("workers"), workers, {
      key: (worker) => worker.model,
      create: () => makeRow(WORKER_TITLES),
      update: (row, worker) =>
        fill(row, [
          worker.model,
          [label(WORKER_NAMES, worker.state), worker.state_reason ?? ""],
          perPool(worker.share, "None"),
        ]),
      retire: () => {},
    });
  }

  #pools(pools) {
    byId("pools-empty").hidden = pools.length > 0;
    syncList(byId("pools"), pools, {
      key: (pool) => pool.id,
      create: createPool,
      update: updatePool,
      retire: () => {},
    });
  }

  #requests(place, requests, report) {
    const waits = place === "waiting";
    const titles = waits
      ? ["Request", "Client", "Class", "Why it waits", "Tokens", "Peak memory (forecast)"]
      : ["Request", "Client", "Class", "State", "Tokens", "Group"];
    const body = byId(place);
    syncList(body, requests, {
      key: (r) => r.id,
      inUse: this.#inUse,
      create: (r) => this.#createRequest(r, titles),
      update: (row, r) => {
        const reason = r.reason ? explain(report, r.reason) : "";
        const code = reason && reason !== r.reason ? r.reason : "";
        fill(row, waits
          ? [r.id, r.client_id, r.service_class, [reason || "No reason reported yet.", code],
              `${count(r.prompt_tokens)} prompt, up to ${count(r.max_output_tokens)} reply`,
              perPool(r.projected, "Not estimated yet")]
          : [r.id, r.client_id, r.service_class, [label(REQUEST_STATES, r.state), reason],
              `${count(r.prompt_tokens)} prompt, ${count(r.generated_tokens)} of ${count(r.max_output_tokens)} reply`,
              r.group_id === null || r.group_id === undefined ? "None" : String(r.group_id)]);
        row.classList.remove("retired");
        setBlocked(row.button_, false);
        setText(row.note_, this.#notes.get(String(r.id)) ?? "");
      },
      // Only reached while the row is in use.
      retire: (row) => {
        const started = this.#live.has(row.dataset.key);
        row.classList.add("retired");
        setBlocked(row.button_, !started);
        setText(row.note_, started ? "Now an active request." : "No longer in the queue or active.");
      },
    });
    byId(`${place}-table`).hidden = body.children.length === 0;
    byId(`${place}-empty`).hidden = body.children.length > 0;
  }

  #createRequest(request, titles) {
    const row = makeRow(titles);
    const id = String(request.id);
    const last = el("td", "action");
    last.setAttribute("role", "cell");
    row.button_ = el("button", "", "Cancel");
    row.button_.type = "button";
    row.button_.setAttribute("aria-label", `Cancel request ${id}`);
    row.button_.addEventListener("click", () => {
      if (!isBlocked(row.button_)) this.#askCancel(this.#live.get(id) ?? request);
    });
    row.note_ = el("span", "more");
    last.append(row.button_, row.note_);
    row.append(last);
    return row;
  }

  #groups(groups) {
    byId("groups-table").hidden = groups.length === 0;
    byId("groups-empty").hidden = groups.length > 0;
    syncList(byId("groups"), groups, {
      key: (group) => group.id,
      create: () =>
        makeRow(["Group", "Class", "State", "Requests", "Reserved (forecast)", "Padding (forecast)"]),
      update: (row, group) =>
        fill(row, [
          String(group.id),
          group.service_class,
          group.paused ? "Paused" : "Running",
          list(group.request_ids).join(", ") || "None",
          perPool(group.reserved, mib(0)),
          isNumber(group.padding_percent) ? `${group.padding_percent.toFixed(1)}%` : UNKNOWN,
        ]),
      retire: () => {},
    });
  }
}

const WORKER_TITLES = ["Model", "State", "Memory share"];

function createWorkers() {
  const section = el("section");
  section.id = "workers-section";
  section.setAttribute("aria-labelledby", "workers-title");
  const title = el("h3", "", "Models ");
  title.id = "workers-title";
  title.append(el("span", "stale-tag", "Stale"));
  const table = el("table");
  table.setAttribute("role", "table");
  table.setAttribute("aria-labelledby", "workers-title");
  const head = el("thead");
  head.setAttribute("role", "rowgroup");
  const row = el("tr");
  row.setAttribute("role", "row");
  for (const name of WORKER_TITLES) {
    const node = el("th", "", name);
    node.setAttribute("role", "columnheader");
    node.scope = "col";
    row.append(node);
  }
  head.append(row);
  const body = el("tbody");
  body.id = "workers";
  body.setAttribute("role", "rowgroup");
  table.append(head, body);
  const hint = el("p", "hint", "Each model has its own share of the budget. A share is not lent to another model.");
  section.append(title, hint, table);
  return section;
}

function createPool(pool) {
  const node = el("li");
  node.append(el("h4", "", String(pool.id)), el("p", "hint", label(POOLS, pool.kind)));
  const bars = el("div", "bars");
  bars.setAttribute("aria-hidden", "true");
  node.bars_ = {};
  for (const name of ["measured", "forecast"]) {
    const track = el("div", "track");
    node.bars_[name] = el("div", `bar ${name}`);
    track.append(node.bars_[name]);
    bars.append(track);
  }
  node.scale_ = el("p", "scale");
  bars.append(node.scale_);
  const facts = el("dl", "facts");
  node.values_ = {};
  for (const [name, title, kind] of [
    ["budget", "Budget", "Setting"],
    ["in_use", "In use", "Measured"],
    ["reserved", "Reserved", "Forecast"],
    ["projected_peak", "Peak of the running work", "Forecast"],
    ["available", "Available", "Measured"],
    ["baseline", "In use when idle", "Measured"],
    ["total", "Total", "Machine"],
  ]) {
    const fact = el("div", kind.toLowerCase());
    const term = el("dt", "", `${title} `);
    term.append(el("span", `kind ${kind.toLowerCase()}`, kind));
    node.values_[name] = el("dd", "main");
    fact.append(term, node.values_[name]);
    facts.append(fact);
  }
  node.append(bars, facts);
  return node;
}

function updatePool(node, pool) {
  for (const [name, value] of Object.entries(node.values_)) {
    setText(value, mib(pool[name]));
    value.classList.toggle("unknown", !isNumber(pool[name]));
  }
  // Both bars share one scale, which grows if a value goes above the budget.
  const top = Math.max(1, ...[pool.budget, pool.in_use, pool.reserved].filter(isNumber));
  for (const [name, value] of [["measured", pool.in_use], ["forecast", pool.reserved]]) {
    const bar = node.bars_[name];
    bar.parentElement.classList.toggle("no-reading", !isNumber(value));
    bar.style.width = isNumber(value) ? `${(100 * value) / top}%` : "0";
  }
  const over = top > pool.budget;
  setText(node.scale_, over ? `Full width: ${mib(top)}, above the budget` : `Full width: ${mib(top)}, the budget`);
}

export const workerName = (state) => label(WORKER_NAMES, state);
export const reasonText = explain;
