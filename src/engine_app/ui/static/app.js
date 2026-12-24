// Connects the parts of the page. The keys live in variables and input fields, nowhere else.

import { mountControls } from "/ui/controls/controls.js";
import { announce, byId, setText } from "./dom.js";
import { Playground } from "./playground.js";
import { Poller, cleanKey, errorMessage, request } from "./poller.js";
import { StatusView, hasReport, reasonText, workerName } from "./status.js";

let report = null;
let canceling = null;
let wasStale = false;

const view = new StatusView({ askCancel, inUse: (id) => canceling !== null && canceling === id });
const poller = new Poller({ onReport, onChange: showFreshness, onRefused });
const controls = mountControls(byId("controls"), {
  request: (path, options) => request(path, poller.key, options),
  onChange: () => poller.refresh(),
});
new Playground({
  fallbackKey: () => poller.key,
  explain: (code) => reasonText(report ?? {}, code),
});

function duration(seconds) {
  const s = Math.floor(seconds);
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} s`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
}

function onReport(next) {
  view.render(next);
  controls.update(next);
  byId("report").hidden = false;
  if (report === null) {
    announce(`Status loaded. Worker: ${workerName(next.state)}.`);
  } else if (report.state !== next.state || report.pressure !== next.pressure) {
    announce(`Worker: ${workerName(next.state)}. Memory pressure: ${next.pressure}.`);
  }
  report = next;
}

function showFreshness() {
  const { age, stale, error, paused, nextTryAt } = poller;
  const outdated = stale || (age === null && error !== "");
  const line = [];
  if (age === null) line.push(error ? "No status yet." : "Waiting for the first status.");
  else if (!hasReport(report) && !stale) {
    line.push(`The worker has not sent a report. Checked ${duration(age)} ago.`);
  } else if (stale) line.push(`Stale. These numbers are ${duration(age)} old.`);
  else line.push(`Updated ${duration(age)} ago.`);
  if (error) line.push(error);
  else if (stale && !paused && !poller.busy) line.push("The service has no newer report.");
  if (paused) line.push("Updates are paused.");
  else if (error && nextTryAt !== null) {
    line.push(`Trying again in ${duration(Math.max(0, Math.ceil((nextTryAt - Date.now()) / 1000)))}.`);
  }
  setText(byId("freshness"), line.join(" "));
  byId("connected").classList.toggle("stale", outdated);
  setText(byId("pause"), paused ? "Resume updates" : "Pause updates");
  // Only changes are read out. The age itself would never stop talking.
  if (outdated !== wasStale && !paused && !poller.busy) {
    announce(outdated ? `Status is stale. ${error}` : "Status is up to date again.");
    wasStale = outdated;
  }
}

setInterval(() => {
  if (poller.key !== null && !document.hidden) showFreshness();
}, 1000);

function disconnect(message) {
  // Read this first: hiding the focused element would drop focus to the top of the page.
  const inside = byId("connected").contains(document.activeElement) || byId("cancel-dialog").open;
  byId("cancel-dialog").close();
  poller.stop();
  view.clear();
  controls.clear();
  report = null;
  wasStale = false;
  byId("connected").hidden = true;
  byId("report").hidden = true;
  byId("key-form").hidden = false;
  setText(byId("key-error"), message);
  if (inside) byId("operator-key").focus();
}

function onRefused(message) {
  disconnect(message);
  byId("operator-key").setAttribute("aria-invalid", "true");
}

byId("key-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const field = byId("operator-key");
  const key = cleanKey(field.value);
  if (key === null) {
    field.setAttribute("aria-invalid", "true");
    setText(byId("key-error"), field.value.trim() ? "This key has characters that no key has." : "Enter the operator key.");
    field.focus();
    return;
  }
  field.removeAttribute("aria-invalid");
  field.value = "";
  setText(byId("key-error"), "");
  byId("connected").hidden = false;
  byId("refresh").focus();
  byId("key-form").hidden = true;
  poller.start(key);
  showFreshness();
});

byId("refresh").addEventListener("click", () => poller.refresh());
byId("pause").addEventListener("click", () => poller.setPaused(!poller.paused));
byId("forget").addEventListener("click", () => disconnect(""));

function askCancel(target) {
  canceling = String(target.id);
  setText(
    byId("cancel-text"),
    `Request ${target.id} from ${target.client_id} will end. Its reply cannot be continued.`,
  );
  byId("cancel-dialog").showModal();
}

byId("cancel-dialog").addEventListener("close", () => {
  // This event comes late. The dialog may be open again, for another request.
  if (!byId("cancel-dialog").open) canceling = null;
});
byId("cancel-keep").addEventListener("click", () => byId("cancel-dialog").close());
byId("cancel-confirm").addEventListener("click", () => {
  const id = canceling;
  byId("cancel-dialog").close();
  if (id !== null) cancel(id);
});

async function cancel(id) {
  const tell = (text) => {
    view.note(id, text);
    announce(`Request ${id}: ${text}`);
  };
  tell("Canceling.");
  try {
    const response = await request(`/api/requests/${encodeURIComponent(id)}`, poller.key, { method: "DELETE" });
    if (!response.ok) {
      tell(await errorMessage(response));
    } else if (response.status === 200) {
      const { state } = await response.json();
      tell(state === "canceled" ? "Canceled." : "It had already ended.");
    }
    poller.refresh();
  } catch {
    tell("Not canceled. The service cannot be reached.");
  }
}
