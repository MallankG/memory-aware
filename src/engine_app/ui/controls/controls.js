// Live controls for the operator: memory budget, groups and the class of waiting requests.
//
//   import { mountControls } from "/ui/controls/controls.js";
//   const controls = mountControls(section, { request });
//   controls.update(status);   // with every answer of GET /api/status
//   controls.clear();          // when the operator key is forgotten
//
// `section` has a heading that can take the focus. The part adds the rest below it.
//
// `request(path, options)` works like fetch and adds the operator key. This file never sees
// the key. All values are written as text, never as HTML, because clients choose some of them.

const MIB = 1024 * 1024;
const CLASSES = ["interactive", "normal", "background"];

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

const mib = (bytes) => Math.ceil(bytes / MIB);
const show = (number) => `${number.toLocaleString("en-US")} MiB`;

// Keeps one row per key, so that polling does not take away the focus or a choice.
function keyedRows(body, items, key, create, onFocusLost) {
  const old = new Map([...body.children].map((row) => [row.dataset.key, row]));
  items.forEach((item, index) => {
    const name = String(key(item));
    let row = old.get(name);
    old.delete(name);
    if (!row) {
      row = create(item);
      row.dataset.key = name;
    }
    if (body.children[index] !== row) body.insertBefore(row, body.children[index] ?? null);
    row.show(item);
  });
  for (const row of old.values()) {
    if (row.contains(document.activeElement)) onFocusLost();
    row.remove();
  }
}

function withRole(role, node) {
  node.setAttribute("role", role);
  return node;
}

// Roles, because the page turns rows into blocks in narrow windows, which hides the table.
function table(caption, ...headings) {
  const body = withRole("rowgroup", element("tbody"));
  const names = headings.map((t) => withRole("columnheader", element("th", { scope: "col", textContent: t })));
  const head = withRole("rowgroup", element("thead", {}, withRole("row", element("tr", {}, ...names))));
  const title = element("caption", { textContent: caption });
  return [withRole("table", element("table", {}, title, head, body)), body];
}

// The page shows the label beside the value when a row is a block.
function cell(label, ...children) {
  const node = withRole("cell", element("td", {}, element("span", {}, ...children)));
  node.dataset.label = label;
  return node;
}

export function mountControls(root, { request, onChange = () => {} }) {
  let status = null;
  let previewed = null; // The budget and generation that a preview called safe.
  let busy = false;
  let session = 0; // Answers from before clear() must not bring old values back.

  const heading = root.querySelector("h2, h3");
  const message = element("p", { className: "lc-message" });
  message.setAttribute("role", "status");
  const pools = element("div", { className: "lc-pools" });
  const preview = element("button", { type: "submit", textContent: "Preview" });
  const apply = element("button", { type: "button", textContent: "Apply", disabled: true });
  const form = element("form", { noValidate: true }, pools, preview, " ", apply);
  const [groups, groupRows] = table("Groups", "Group", "Class", "Requests", "State", "Action");
  const [queue, queueRows] = table("Class of waiting requests", "Request", "Client", "Class", "Action");
  const note = element("p", {
    className: "lc-note",
    textContent: "A paused group keeps its memory and its place, so other work may still wait.",
  });
  root.classList.add("live-controls");
  root.append(message, form, groups, note, queue);

  function say(text, isError = false) {
    message.textContent = text;
    message.classList.toggle("lc-error", isError);
  }

  // Sends one change at a time and reads the status again, whatever the answer was.
  async function send(path, options, done) {
    if (busy) return;
    busy = true;
    const mine = session;
    root.setAttribute("aria-busy", "true");
    say("Waiting for the next step of the model.");
    try {
      const response = await request(path, options);
      const answer = await response.json().catch(() => ({}));
      if (mine !== session) return;
      if (response.ok) done(answer);
      else refused(answer);
    } catch {
      if (mine !== session) return;
      say("The service did not answer. Check the status before you try again.", true);
    } finally {
      busy = false;
      root.removeAttribute("aria-busy");
    }
    await refresh().catch(() => {});
    onChange();
  }

  function refused(answer) {
    const parts = [answer.error?.message ?? "The service refused the change."];
    if (answer.error?.code === "stale_version") parts.push("Look at the new values and try again.");
    const blockers = answer.details?.blockers ?? [];
    if (blockers.length) parts.push(`Running requests: ${blockers.join(", ")}.`);
    say(parts.join(" "), true);
  }

  const json = (method, body) => ({
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  // Budget

  function forgetPreview() {
    previewed = null;
    apply.disabled = true;
  }

  // Only what the operator changed. Other pools keep their budget.
  function wanted() {
    const changes = {};
    for (const input of pools.querySelectorAll("input")) {
      if (!input.dataset.changed) continue;
      if (!/^[0-9]{1,12}$/.test(input.value.trim())) {
        say("Enter a budget as whole MiB.", true);
        input.focus();
        return null;
      }
      changes[input.dataset.pool] = Number(input.value.trim());
    }
    if (Object.keys(changes).length) return changes;
    say("Change a budget first.", true);
    return null;
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    forgetPreview();
    const budget = status && wanted();
    if (!budget) return;
    const change = { generation: status.generation, budget_mib: budget };
    send("/api/settings", json("PUT", { mode: "preview", ...change }), (answer) => {
      const peaks = Object.entries(answer.projected_mib).map(([pool, size]) => `${pool} ${show(size)}`);
      say(`This budget is safe now. Projected peak: ${peaks.join(", ")}. ${answer.message}`.trim());
      if (JSON.stringify(wanted()) !== JSON.stringify(budget)) return; // Edited meanwhile.
      previewed = change;
      apply.disabled = false;
    });
  });

  apply.addEventListener("click", () => {
    if (!previewed || busy) return;
    const change = previewed;
    preview.focus(); // Apply is about to be disabled, and the focus must not get lost.
    forgetPreview();
    send("/api/settings", json("PUT", { mode: "apply", ...change }), (answer) => {
      for (const input of pools.querySelectorAll("input")) delete input.dataset.changed;
      say(`The new budget is in use. ${answer.message}`.trim());
    });
  });

  function createPool(pool) {
    const input = element("input", { inputMode: "numeric", autocomplete: "off" });
    input.dataset.pool = pool.id;
    const now = element("span", { className: "lc-now" });
    const row = element("p", {}, element("label", {}, `${pool.id} budget in MiB `, input), " ", now);
    input.addEventListener("input", () => {
      input.dataset.changed = "yes";
      forgetPreview();
    });
    row.show = (latest) => {
      if (!input.dataset.changed) input.value = mib(latest.budget);
      const used = latest.in_use === null ? "not measured" : show(mib(latest.in_use));
      now.textContent = `Now ${show(mib(latest.budget))}. In use: ${used}. Reserved: ${show(mib(latest.reserved))}.`;
    };
    return row;
  }

  // Groups

  function createGroup(first) {
    const cells = ["Class", "Requests", "State"].map((label) => cell(label));
    const button = element("button", { type: "button" });
    let group = first;
    button.addEventListener("click", () => {
      const action = group.paused ? "resume" : "pause";
      const headers = { "If-Match": `"${group.version}"` };
      send(`/api/groups/${encodeURIComponent(group.id)}/${action}`, { method: "POST", headers }, () =>
        say(`Group ${group.id} is ${action === "pause" ? "paused" : "running again"}.`),
      );
    });
    const row = withRole("row", element("tr", {}, cell("Group", String(first.id)), ...cells, cell("", button)));
    row.show = (latest) => {
      group = latest;
      cells[0].firstChild.textContent = latest.service_class;
      cells[1].firstChild.textContent = latest.request_ids.join(", ");
      cells[2].firstChild.textContent = latest.paused ? "Paused" : "Running";
      button.textContent = latest.paused ? "Resume" : "Pause";
      button.setAttribute("aria-label", `${button.textContent} group ${latest.id}`);
    };
    return row;
  }

  // Waiting requests

  function createWaiting(first) {
    const choice = element("select", {}, ...CLASSES.map((name) => new Option(name)));
    choice.setAttribute("aria-label", `Class of ${first.id}`);
    const button = element("button", { type: "button", textContent: "Change class" });
    button.setAttribute("aria-label", `Change the class of ${first.id}`);
    let touched = false;
    choice.addEventListener("change", () => (touched = true));
    button.addEventListener("click", () => {
      const body = json("PATCH", { service_class: choice.value });
      send(`/api/requests/${encodeURIComponent(first.id)}`, body, (answer) => {
        touched = false;
        say(`Request ${first.id} is now ${answer.service_class}.`);
      });
    });
    const cells = [cell("Request", first.id), cell("Client", first.client_id), cell("Class", choice), cell("", button)];
    const row = withRole("row", element("tr", {}, ...cells));
    row.show = (latest) => {
      if (!touched) choice.value = latest.service_class;
    };
    return row;
  }

  function update(latest) {
    if (previewed && latest.generation !== previewed.generation) {
      forgetPreview();
      say("The settings were changed elsewhere. Preview the budget again.", true);
    }
    status = latest;
    const lost = () => heading.focus();
    const budgets = latest.pools.filter((pool) => pool.kind !== "cells");
    const waiting = latest.requests.filter((r) => r.state === "queued");
    keyedRows(pools, budgets, (pool) => pool.id, createPool, lost);
    keyedRows(groupRows, latest.groups, (group) => group.id, createGroup, lost);
    keyedRows(queueRows, waiting, (r) => r.id, createWaiting, lost);
    groups.hidden = note.hidden = latest.groups.length === 0;
    queue.hidden = waiting.length === 0;
  }

  async function refresh() {
    const mine = session;
    const response = await request("/api/status", {});
    const latest = response.ok ? await response.json() : null;
    if (latest && mine === session) update(latest);
  }

  function clear() {
    session += 1;
    status = null;
    forgetPreview();
    for (const body of [pools, groupRows, queueRows]) body.replaceChildren();
    say("");
  }

  return { update, refresh, clear };
}
