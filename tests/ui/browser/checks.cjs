// Real browser checks. Usage: node checks.cjs NAME ADDRESS, or node checks.cjs --probe
"use strict";

const assert = require("node:assert/strict");
const path = require("node:path");

const OPERATOR = "operator-key";
const CLIENT = "chat-key";
const [, , name, address] = process.argv;

const encode = (text) => Buffer.from(text, "utf8");
const frame = (content, finish = null) =>
  `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content }, finish_reason: finish }] })}\n\n`;
const set = (values) =>
  fetch(`${address}/test/set`, { method: "POST", body: JSON.stringify(values) });
const setChunks = (chunks, more = {}) =>
  set({ chunks: chunks.map((c) => Buffer.from(c).toString("base64")), ...more });
const log = async () => (await fetch(`${address}/test/log`)).json();
const focusedId = (page) => page.evaluate(() => document.activeElement.id);

async function until(check, what) {
  const end = Date.now() + 8000;
  while (Date.now() < end) {
    if (await check()) return;
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  assert.fail(`never happened: ${what}`);
}

async function text(page, selector, pattern) {
  let last = "";
  const matches = async () => pattern.test((last = await page.locator(selector).innerText()));
  await until(matches, `${selector} ${pattern}`).catch((error) => {
    throw new Error(`${error.message}, last text: ${last}`);
  });
}

async function connect(page) {
  await page.locator("#operator-key").fill(OPERATOR);
  await page.keyboard.press("Enter");
  await page.locator("#report").waitFor();
}

/** Changes the recorded report. */
async function report(change) {
  const headers = { Authorization: `Bearer ${OPERATOR}` };
  const body = await (await fetch(`${address}/api/status`, { headers })).json();
  change(body);
  await set({ status: body });
}

async function send(page, message = "Hello") {
  await page.locator("#chat-key").fill(CLIENT);
  await page.locator("#chat-message").fill(message);
  await page.locator("#send").click();
}

async function tabTo(page, selector) {
  for (let i = 0; i < 60; i++) {
    await page.keyboard.press("Tab");
    if (await page.evaluate((s) => document.activeElement.matches(s), selector)) return;
  }
  assert.fail(`Tab never reached ${selector}`);
}

const overflow = (page) =>
  page.evaluate(() => {
    const limit = document.documentElement.clientWidth;
    const wide = [...document.querySelectorAll("body *")]
      .filter((n) => n.checkVisibility() && !n.closest(".visually-hidden, .skip, thead"))
      .filter((n) => n.getBoundingClientRect().right > limit + 1)
      .map((n) => `${n.tagName}#${n.id}.${n.className}`);
    return { scrolls: document.documentElement.scrollWidth > limit, wide };
  });

/** Visible text with less contrast than WCAG AA asks for, and controls and bars below 3:1. */
const lowContrast = (page) =>
  page.evaluate(() => {
    const parse = (color) => {
      const [r, g, b, a = 1] = color.match(/[\d.]+/g).map(Number);
      return { rgb: [r, g, b], a };
    };
    const light = ([r, g, b]) => {
      const f = (v) => ((v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
      return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
    };
    const ratio = (a, b) => {
      const [hi, lo] = [light(a), light(b)].sort((x, y) => y - x);
      return (hi + 0.05) / (lo + 0.05);
    };
    const behind = (node) => {
      for (let n = node; n; n = n.parentElement) {
        const { rgb, a } = parse(getComputedStyle(n).backgroundColor);
        if (a === 1) return rgb;
      }
      return [255, 255, 255];
    };
    const problems = [];
    let checked = 0;
    const expect = (least, found, what) => {
      checked += 1;
      if (found < least) problems.push(`${found.toFixed(2)} ${what}`);
    };
    for (const node of document.querySelectorAll("body *")) {
      if (!node.checkVisibility()) continue;
      const style = getComputedStyle(node);
      const color = parse(style.color).rgb;
      const what = `${node.tagName}#${node.id} ${node.textContent.slice(0, 40)}`;
      const own = [...node.childNodes].some((c) => c.nodeType === 3 && c.data.trim());
      if (own || node.matches("input, textarea")) expect(4.5, ratio(color, behind(node)), `text ${what}`);
      if (node.matches("input, textarea, button")) {
        expect(3, ratio(parse(style.borderTopColor).rgb, behind(node.parentElement)), `border ${what}`);
      }
      if (node.matches(".bar.measured")) expect(3, ratio(behind(node), behind(node.parentElement)), "bar");
    }
    return { checked, problems };
  });

/** Short words that are broken over two lines. */
const brokenWords = (page) =>
  page.evaluate(() => {
    const found = [];
    for (const node of document.querySelectorAll("th, button, dt, .main, .more")) {
      const head = node.closest("thead");
      // In the narrow layout only screen readers get the table heads.
      if (!node.checkVisibility() || (head && getComputedStyle(head).position === "absolute")) continue;
      for (const part of node.childNodes) {
        for (const word of part.nodeType === 3 ? part.data.matchAll(/\S+/g) : []) {
          const range = document.createRange();
          range.setStart(part, word.index);
          range.setEnd(part, word.index + word[0].length);
          const lines = new Set([...range.getClientRects()].map((r) => Math.round(r.top)));
          if (word[0].length <= 12 && lines.size > 1) found.push(word[0]);
        }
      }
    }
    return found;
  });

const checks = {
  async ui_01_loads_without_key_and_shows_no_data(page) {
    assert.equal(await page.locator("#connected").isVisible(), false);
    assert.equal(await page.locator("#operator-key").isVisible(), true);
    assert.deepEqual((await log()).urls, []);
  },

  async ui_01_shows_blockers_and_unknown_values(page) {
    await connect(page);
    const overview = await page.locator("#overview").innerText();
    assert.match(overview, /Slowed down/);
    assert.match(overview, /Memory is low\. New work waits/);
    assert.match(overview, /Estimated from memory readings/);
    assert.match(overview, /Memory used by the engine/);
    assert.match(overview, /3 requests/);
    assert.match(overview, /2: Waiting for memory\. It starts when/);
    assert.match(overview, /1: wait_padding/, "a reason without text shows its code");
    const row = await page.locator('#waiting tr[data-key="req_3"]').innerText();
    assert.match(row, /Waiting for memory/);
    assert.match(row, /wait_memory/);
    assert.match(row, /3,484 MiB/);
    const facts = await page.locator('#pools > li[data-key="gpu0"] .facts > div').allInnerTexts();
    const flat = facts.map((fact) => fact.replace(/\s+/g, " ").toLowerCase());
    assert.deepEqual(flat, [
      "budget setting 4,096 mib",
      "in use measured unknown",
      "reserved forecast 512 mib",
      "peak of the running work forecast unknown",
      "available measured unknown",
      "in use when idle measured 1,024 mib",
      "total machine 8,192 mib",
    ]);
    assert.equal(await page.locator('#pools > li[data-key="gpu0"] .track.no-reading').count(), 1);
    const slanted = await page.evaluate(() =>
      [...document.querySelectorAll("#report .main")]
        .filter((n) => getComputedStyle(n).fontStyle === "italic")
        .map((n) => n.textContent));
    const reserved = ["294 MiB", "2,600 MiB", "512 MiB", "unknown"];
    const peaks = Array(3).fill("3,484 MiB");
    assert.deepEqual(slanted, [...reserved, ...peaks, "231 MiB", "0.0%", "63 MiB", "16.7%"]);
    assert.equal(await page.locator("#active tr").count(), 2);
    assert.match(await page.locator("#groups").innerText(), /Paused/);
  },

  async ui_01_lists_the_workers_of_several_models(page) {
    await connect(page);
    assert.equal(await page.locator("#workers-section").count(), 0, "one model needs no table");
    const GIB = 1024 ** 3;
    await report((r) => {
      r.workers = [
        { model: "coder", state: "ready", state_reason: "", share: { unified: 3 * GIB } },
        { model: "<b>small</b>", state: "failed", state_reason: "Not working.", share: {} },
      ];
    });
    await page.locator("#refresh").click();
    await text(page, '#workers tr[data-key="coder"]', /coder\s+Ready\s+3,072 MiB/);
    await text(page, "#workers tr:last-child", /<b>small<\/b>\s+Failed\s+Not working\.\s+None/);
    await report((r) => { r.workers = []; });
    await page.locator("#refresh").click();
    await page.locator("#workers-section").waitFor({ state: "detached" });
  },

  async ui_01_without_a_worker_report_nothing_looks_like_zero(page) {
    await fetch(`${address}/test/no-report`, { method: "POST" });
    await connect(page);
    await text(page, "#freshness", /^The worker has not sent a report\. Checked \d s ago\.$/);
    const overview = await page.locator("#overview").innerText();
    assert.match(overview, /Loading the model/);
    assert.match(overview, /Active\s+unknown\s+Waiting\s+unknown/i);
    assert.doesNotMatch(overview, /Estimated|0 requests/);
    for (const part of ["pools", "waiting", "active", "groups"]) {
      await text(page, `#${part}-empty`, /^Unknown\./);
    }
  },

  async ui_01_shows_every_worker_state(page) {
    await connect(page);
    const wanted = {
      starting: /Starting/,
      loading: /Loading the model/,
      ready: /Ready/,
      critical: /Critically low/,
      draining: /Stopping/,
      failed: /Failed/,
      brand_new_state: /brand_new_state/,
    };
    for (const [state, pattern] of Object.entries(wanted)) {
      await report((r) => Object.assign(r, { state, pools: [], requests: [], groups: [] }));
      await page.locator("#refresh").click();
      await text(page, "#overview", pattern);
    }
    assert.equal(await page.locator("#pools-empty").isVisible(), true);
  },

  async ui_01_marks_stale_data_and_backs_off(page) {
    await page.clock.install();
    await page.reload();
    await connect(page);
    await text(page, "#freshness", /^Updated \d s ago/);
    assert.equal(await page.locator("#waiting-title .stale-tag").isVisible(), false);
    await set({ status_code: 503 });
    const before = (await log()).polls;
    await page.clock.runFor(2100);
    await text(page, "#freshness", /^Stale\. These numbers are \d s old\. The worker is restarting\. Trying again in \d s/);
    for (const title of await page.locator("#report h3").all()) assert.match(await title.innerText(), /Stale/);
    // The waits are now 4, 8 and 16 seconds, not 2.
    for (let i = 0; i < 28; i++) {
      await page.clock.runFor(1000);
      // Gives a poll that just started the time to end.
      await page.evaluate(() => fetch("/ui/icon.svg").then((r) => r.text()));
    }
    const polls = (await log()).polls - before;
    assert.ok(polls >= 3 && polls <= 4, `${polls} polls in 30 s`);
    await text(page, "#freshness", /These numbers are \d\d s old/);
    assert.match(await page.locator("#overview").innerText(), /3 requests/, "old numbers stay readable");
    await set({ status_code: 200 });
    await page.locator("#refresh").click();
    await text(page, "#freshness", /^Updated/);
    assert.equal(await page.locator("#waiting-title .stale-tag").isVisible(), false);
  },

  async ui_01_marks_an_old_report_stale_although_polling_works(page) {
    await report((r) => { r.report_age_s = 75; });
    await connect(page);
    await text(page, "#freshness", /^Stale\. These numbers are 1 min 1\d s old\. The service has no newer report/);
    assert.equal(await page.locator("#capacity-title .stale-tag").isVisible(), true);
  },

  async ui_01_polls_never_overlap_and_stop_in_hidden_tabs(page) {
    await page.clock.install();
    await page.reload();
    await connect(page);
    await set({ hold_status: true });
    await page.clock.runFor(2500);
    await until(async () => (await log()).polls >= 2, "a poll that hangs");
    for (let i = 0; i < 5; i++) await page.locator("#refresh").click();
    await page.clock.runFor(5000);
    assert.equal((await log()).most_polls_at_once, 1);
    const hide = (hidden) =>
      page.evaluate((value) => {
        Object.defineProperty(document, "hidden", { configurable: true, get: () => value });
        document.dispatchEvent(new Event("visibilitychange"));
      }, hidden);
    await hide(true);
    await set({ hold_status: false });
    const { polls } = await log();
    await page.clock.runFor(60_000);
    assert.equal((await log()).polls, polls);
    await hide(false);
    await until(async () => (await log()).polls === polls + 1, "a poll when the tab is back");
  },

  async ui_01_updates_can_be_paused(page) {
    await page.clock.install();
    await page.reload();
    await connect(page);
    await page.locator("#pause").click();
    const { polls } = await log();
    await page.clock.runFor(20_000);
    assert.equal((await log()).polls, polls);
    await text(page, "#freshness", /^Stale\. These numbers are 2\d s old\. Updates are paused\.$/);
    await page.locator("#pause").click();
    await text(page, "#freshness", /^Updated/);
  },

  async ui_01_refused_key_removes_the_data(page) {
    await page.locator("#operator-key").fill(CLIENT);
    await page.keyboard.press("Enter");
    await text(page, "#key-error", /needs the operator key/);
    assert.equal(await page.locator("#connected").isVisible(), false);
    assert.equal(await focusedId(page), "operator-key");
    await page.locator("#operator-key").fill("a\u{1F511}b");
    await page.keyboard.press("Enter");
    await text(page, "#key-error", /characters/);
    await connect(page);
    await page.locator("#forget").click();
    assert.equal(await page.locator("#overview").evaluate((n) => n.textContent), "");
    assert.equal(await focusedId(page), "operator-key");
  },

  async ui_01_api_text_is_never_html_and_keys_stay_in_memory(page) {
    const attack = '<img src=x onerror="document.title=1"><b>bold</b>';
    await report((r) => {
      Object.assign(r, { state_reason: attack, model: attack, missing_sensors: [attack] });
      r.reasons.wait_memory = attack;
      r.requests[2].client_id = attack;
      r.pools[0].id = attack;
    });
    await setChunks([frame(attack), "data: [DONE]\n\n"]);
    await connect(page);
    await send(page);
    await text(page, "#reply-state", /^Complete/);
    assert.equal(await page.locator("#reply").innerText(), attack);
    assert.equal(await page.locator("main img, main b").count(), 0);
    assert.equal(await page.title(), "Engine status");
    const stored = () => localStorage.length + sessionStorage.length + document.cookie.length;
    assert.equal(await page.evaluate(stored), 0);
    assert.equal(page.url(), `${address}/`);
    for (const url of (await log()).urls) assert.doesNotMatch(url, /-key/);
  },

  async ui_02_streams_and_shows_queue_comments(page) {
    const wait = ": queued reason=wait_memory\n\n";
    await setChunks([wait], { hold_chat: true });
    await connect(page);
    await send(page, "Marker?");
    await text(page, "#reply-state", /^Waiting for memory\. It starts when/);
    const rest = [frame("Hel"), frame("lo"), frame("", "stop"), "data: [DONE]\n\n"];
    await setChunks([wait, ...rest], { hold_chat: false });
    await text(page, "#reply-state", /^Complete\.$/);
    assert.equal(await page.locator("#reply").innerText(), "Hello");
    const [chat] = (await log()).chats;
    assert.equal(chat.headers["x-queue-events"], "1");
    assert.match(chat.headers["x-request-id"], /^[A-Za-z0-9._-]{1,64}$/);
    const messages = [{ role: "user", content: "Marker?" }];
    assert.deepEqual(chat.body, { model: "coder", messages, stream: true });
  },

  async ui_02_parses_a_stream_split_at_every_byte(page) {
    const words = "Größe 你好 \u{1F44D}\u{1F3FD} fin";
    const frames = [...words].map((c) => frame(c)).join("");
    for (const end of ["\n", "\r\n", "\r"]) {
      const whole = `\uFEFF: queued\n\n${frames}event: x\ndata: [DONE]\n\n`;
      const bytes = encode(whole.replaceAll("\n", end));
      const result = await page.evaluate(async (all) => {
        const { SseParser } = await import("/ui/sse.js");
        const read = (chunks) => {
          const parser = new SseParser();
          return JSON.stringify(chunks.flatMap((c) => parser.feed(Uint8Array.from(c))));
        };
        const expected = read([all]);
        let same = read(all.map((b) => [b])) === expected;
        for (let i = 1; i < all.length; i++) {
          same &&= read([all.slice(0, i), [], all.slice(i)]) === expected;
        }
        return { same, events: JSON.parse(expected) };
      }, [...bytes]);
      assert.ok(result.same, `line ending ${JSON.stringify(end)}`);
      const { events } = result;
      assert.deepEqual(events[0], { comment: "queued" });
      assert.deepEqual(events.at(-1), { event: "x", data: "[DONE]" });
      const contents = events.slice(1, -1).map((e) => JSON.parse(e.data).choices[0].delta.content);
      assert.equal(contents.join(""), words);
    }
    // The same through the network, in single bytes.
    await setChunks([...encode(`${frame("你\u{1F44D}")}data: [DONE]\n\n`)].map((b) => [b]));
    await send(page);
    await text(page, "#reply-state", /^Complete/);
    assert.equal(await page.locator("#reply").innerText(), "你\u{1F44D}");
  },

  async ui_02_stop_labels_text_incomplete_and_ends_the_request(page) {
    await setChunks([frame("Partial")], { hold_chat: true });
    await send(page);
    await text(page, "#reply", /Partial/);
    await tabTo(page, "#stop");
    await page.keyboard.press("Enter");
    await text(page, "#reply-state", /^Incomplete\. You stopped it\.$/);
    assert.equal(await page.locator("#reply").innerText(), "Partial");
    assert.equal(await focusedId(page), "stop", "focus stays on the button");
    await until(async () => (await log()).closed_streams === 1, "the server sees the disconnect");
  },

  async ui_02_every_broken_ending_is_incomplete(page) {
    const error = { code: "engine_error", message: "The device failed." };
    const failure = `data: ${JSON.stringify({ error })}\n\n`;
    const cases = [
      [[frame("Part"), failure, "data: [DONE]\n\n"], /^Incomplete\. The device failed\./],
      [[frame("Part")], /^Incomplete\. The connection closed before the reply ended/],
      [[frame("Part"), "data: {broken\n\n"], /^Incomplete\. .*cannot read/],
      [[frame("Part", "length"), "data: [DONE]\n\n"], /^Complete, but cut off/],
    ];
    for (const [chunks, pattern] of cases) {
      await setChunks(chunks);
      await send(page);
      await text(page, "#reply-state", pattern);
      assert.equal(await page.locator("#reply").innerText(), "Part");
    }
    await set({ chat_error: "queue_full" });
    await send(page);
    await text(page, "#reply-state", /^Incomplete\. The queue is full\. No text arrived/);
  },

  async ui_03_send_inspect_and_cancel_by_keyboard(page) {
    await setChunks([frame("Hi"), "data: [DONE]\n\n"]);
    const focusedName = () => page.evaluate(() => document.activeElement.ariaLabel);
    await tabTo(page, "#operator-key");
    await page.keyboard.type(OPERATOR);
    await tabTo(page, "#key-form button");
    await page.keyboard.press("Space");
    await page.locator("#report").waitFor();
    assert.equal(await focusedId(page), "refresh", "focus moves to a visible element");
    await tabTo(page, '[aria-label="Cancel request req_4"]');
    await page.keyboard.press("Enter");
    assert.match(await page.locator("#cancel-text").innerText(), /req_4 from chat/);
    await page.keyboard.press("Escape");
    assert.deepEqual((await log()).deleted, []);
    assert.equal(await focusedName(), "Cancel request req_4");
    await page.keyboard.press("Enter");
    await tabTo(page, "#cancel-confirm");
    await page.keyboard.press("Enter");
    await until(async () => (await log()).deleted[0] === "req_4", "the cancel call");
    assert.equal(await focusedName(), "Cancel request req_4");
    await text(page, '#waiting tr[data-key="req_4"]', /Canceling\./);
    await set({ cancel_ends_at_once: true });
    await page.keyboard.press("Enter");
    await tabTo(page, "#cancel-confirm");
    await page.keyboard.press("Enter");
    await text(page, '#waiting tr[data-key="req_4"]', /Canceled\./);
    await tabTo(page, "#chat-message");
    await page.keyboard.type("Hello");
    await tabTo(page, "#send");
    await page.keyboard.press("Enter");
    await text(page, "#reply-state", /^Complete/);
    assert.equal(await focusedId(page), "send");
  },

  async ui_03_cancel_works_right_after_the_dialog_was_closed(page) {
    await connect(page);
    // The browser reports the close later, when the dialog is already open again.
    await page.evaluate(() => {
      const button = document.querySelector('[aria-label="Cancel request req_4"]');
      button.click();
      document.getElementById("cancel-keep").click();
      button.click();
    });
    await page.waitForTimeout(200);
    await page.locator("#cancel-confirm").click();
    await until(async () => (await log()).deleted[0] === "req_4", "the cancel call");
  },

  async ui_03_refresh_keeps_focus_and_the_element_in_use(page) {
    await connect(page);
    await page.locator('[aria-label="Cancel request req_4"]').focus();
    await page.evaluate(() => { window.kept = document.activeElement; });
    const same = () => window.kept === document.activeElement && window.kept.isConnected;
    const change = async (edit, selector, pattern) => {
      await report(edit);
      await text(page, selector, pattern);
      assert.ok(await page.evaluate(same), `focus was lost at ${pattern}`);
    };
    const row = '#waiting tr[data-key="req_4"]';
    // Other rows leave, arrive and change places around the focused one.
    await change((r) => {
      const [a, b, c, d, e] = r.requests;
      r.requests = [a, b, { ...c, id: "req_9" }, e, d, { ...c, id: "req_8" }];
    }, "#waiting", /req_9[^]*req_5[^]*req_4[^]*req_8/);
    await change((r) => { r.requests[4].state = "decode"; }, row, /Now an active request/);
    await change((r) => { r.requests = []; }, row, /No longer in the queue/);
    assert.equal(await page.locator("#waiting tr").count(), 1);
    await page.keyboard.press("Enter");
    assert.equal(await page.locator("#cancel-dialog").isVisible(), false, "it cannot be canceled now");
    await page.locator("#refresh").focus();
    await until(async () => (await page.locator("#waiting tr").count()) === 0, "the old row leaves");
    // Typing goes on through a refresh.
    await page.locator("#chat-message").focus();
    await page.keyboard.type("one ");
    const { polls } = await log();
    await until(async () => (await log()).polls > polls + 1, "another refresh");
    await page.keyboard.type("two");
    assert.equal(await page.locator("#chat-message").inputValue(), "one two");
  },

  async ui_03_live_regions_speak_only_on_changes(page) {
    await connect(page);
    await page.evaluate(() => {
      window.spoken = [];
      for (const node of document.querySelectorAll('[role="status"], [role="alert"], [aria-live]')) {
        new MutationObserver(() => window.spoken.push(node.textContent)).observe(node, {
          childList: true,
          characterData: true,
          subtree: true,
        });
      }
    });
    const spoken = () => page.evaluate(() => window.spoken.filter((s) => !/^Status loaded/.test(s)));
    const first = (await log()).polls;
    await until(async () => (await log()).polls >= first + 2, "two refreshes");
    assert.deepEqual(await spoken(), []);
    await report((r) => { r.state = "draining"; });
    await until(async () => /Worker: Draining/.test(await spoken()), "the state change");
    await page.evaluate(() => { window.spoken = []; });
    await setChunks([...Array(50)].map(() => frame("word ")).concat("data: [DONE]\n\n"));
    await send(page);
    await text(page, "#reply-state", /^Complete/);
    assert.deepEqual(await spoken(), ["Sending", "Writing", "Complete."]);
  },

  async ui_03_names_roles_and_structure(page) {
    await connect(page);
    const problems = await page.evaluate(() => {
      const found = [];
      const all = (selector) => [...document.querySelectorAll(selector)];
      const ids = all("[id]").map((n) => n.id);
      if (new Set(ids).size !== ids.length) found.push("an ID is used twice");
      for (const n of all("[aria-labelledby], [aria-describedby]")) {
        const refs = ["aria-labelledby", "aria-describedby"].map((a) => n.getAttribute(a) ?? "");
        for (const id of refs.join(" ").trim().split(/\s+/)) {
          if (!ids.includes(id)) found.push(`no element ${id}`);
        }
      }
      for (const n of all("input, textarea")) if (!n.labels.length) found.push(`no label ${n.id}`);
      for (const n of all("button")) if (!n.ariaLabel && !n.textContent.trim()) found.push("nameless button");
      if (!document.documentElement.lang || all("main").length !== 1) found.push("no language or main");
      let last = 1;
      for (const n of all("main h2, main h3, main h4")) {
        const level = Number(n.tagName[1]);
        if (level > last + 1) found.push(`heading jumps to ${n.textContent}`);
        last = level;
      }
      return found;
    });
    assert.deepEqual(problems, []);
    // Tables stay tables for assistive technology in both layouts.
    for (const width of [1280, 600]) {
      await page.setViewportSize({ width, height: 800 });
      const table = page.getByRole("table", { name: /Waiting requests/ });
      assert.equal(await table.getByRole("row").count(), 4);
      assert.equal(await table.getByRole("columnheader", { name: "Why it waits" }).count(), 1);
    }
  },

  async ui_03_focus_is_visible_and_nothing_moves(page) {
    await connect(page);
    const seen = new Set();
    for (let i = 0; i < 40; i++) {
      await page.keyboard.press("Tab");
      const state = await page.evaluate(() => {
        const n = document.activeElement;
        const { outlineWidth, outlineStyle } = getComputedStyle(n);
        const visible = parseFloat(outlineWidth) >= 2 && outlineStyle !== "none";
        return { key: n.id || n.ariaLabel || n.className || n.tagName, ok: n === document.body || visible };
      });
      assert.ok(state.ok, `no visible focus on ${state.key}`);
      seen.add(state.key);
    }
    for (const key of ["skip", "send", "Cancel request req_1"]) assert.ok(seen.has(key), key);
    const moving = await page.evaluate(() =>
      [...document.querySelectorAll("*")].filter((n) => {
        const s = getComputedStyle(n);
        return s.animationName !== "none" || s.transitionDuration !== "0s" || s.scrollBehavior !== "auto";
      }).length);
    assert.equal(moving, 0, "no motion at all, so none to reduce");
  },

  async ui_03_no_horizontal_scrolling_at_200_and_400_percent(page) {
    const long = "x".repeat(120);
    await report((r) => {
      Object.assign(r, { model: long, missing_sensors: [long] });
      r.requests[2].client_id = long;
      r.requests[3].id = `req_${"0123456789abcdef".repeat(2)}`;
    });
    await setChunks([frame(long), "data: [DONE]\n\n"]);
    await connect(page);
    await send(page);
    await text(page, "#reply-state", /^Complete/);
    // Zoom makes the window smaller in CSS pixels: 1280 pixels at 200% are 640, at 400% 320.
    for (const width of [1280, 1100, 900, 640, 320]) {
      await page.setViewportSize({ width, height: 720 });
      assert.deepEqual(await overflow(page), { scrolls: false, wide: [] }, `at ${width}`);
      assert.deepEqual(await brokenWords(page), [], `at ${width}`);
    }
    // Larger text alone, without zoom.
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
    assert.deepEqual(await overflow(page), { scrolls: false, wide: [] }, "with large text");
  },

  async ui_03_contrast_in_light_and_dark(page) {
    const folder = process.env.UI_SCREENSHOTS;
    await setChunks([frame("Partial")]);
    await connect(page);
    await send(page);
    await text(page, "#reply-state", /^Incomplete/);
    for (const colorScheme of ["light", "dark"]) {
      await page.emulateMedia({ colorScheme });
      for (const code of [200, 503]) {
        await set({ status_code: code });
        await page.locator("#refresh").click();
        await text(page, "#freshness", code === 200 ? /^Updated/ : /^Stale/);
        const { checked, problems } = await lowContrast(page);
        assert.ok(checked > 60, `only ${checked} parts checked`);
        assert.deepEqual(problems, [], `${colorScheme} ${code}`);
        if (!folder) continue;
        for (const width of [640, 1280]) {
          await page.setViewportSize({ width, height: 800 });
          const file = path.join(folder, `${colorScheme}-${code}-${width}.png`);
          await page.screenshot({ path: file, fullPage: true });
        }
      }
      await page.locator("#forget").click();
      assert.deepEqual((await lowContrast(page)).problems, []);
      await set({ status_code: 200 });
      await connect(page);
    }
  },
};

async function main() {
  const { chromium } = require("playwright");
  const browser = await chromium.launch();
  try {
    if (name === "--probe") return;
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
    const complaints = [];
    page.on("pageerror", (error) => complaints.push(String(error)));
    page.on("console", (message) => {
      // The browser reports every HTTP error by itself. Anything else is ours, or a blocked script.
      if (!/^Failed to load resource/.test(message.text())) complaints.push(message.text());
    });
    await page.goto(address);
    await checks[name](page);
    assert.deepEqual(complaints, []);
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
