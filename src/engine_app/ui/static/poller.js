// Asks for the status again and again: never twice at once, slower after errors, not in hidden tabs.

export const POLL_MS = 2000;
export const MAX_BACKOFF_MS = 30_000;
export const STALE_AFTER_S = 6;
const TIMEOUT_MS = 10_000;

/** The key was refused. Trying again would not help. */
export class KeyRefused extends Error {}

/** Header values must be plain ASCII. Returns null for text that cannot be a key. */
export const cleanKey = (text) => (/^[\x21-\x7e]+$/.test(text.trim()) ? text.trim() : null);

export async function errorMessage(response) {
  try {
    const { error } = await response.json();
    if (typeof error.message === "string" && error.message) return error.message;
  } catch {
    // Not our error format. Fall through to the status code.
  }
  return `The service answered with status ${response.status}.`;
}

export function request(path, key, options = {}) {
  return fetch(path, {
    ...options,
    headers: { ...options.headers, Authorization: `Bearer ${key}` },
    cache: "no-store",
    credentials: "omit",
    redirect: "error",
  });
}

export class Poller {
  #onChange;
  #onReport;
  #onRefused;
  #key = null;
  #timer = null;
  #call = null;
  #failures = 0;
  #received = null;
  paused = false;
  error = "";
  nextTryAt = null;

  /** `onReport` may throw, which counts as an unreadable answer. */
  constructor({ onReport, onChange, onRefused }) {
    this.#onReport = onReport;
    this.#onChange = onChange;
    this.#onRefused = onRefused;
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) this.#halt();
      else if (!this.paused) this.refresh();
    });
  }

  get key() {
    return this.#key;
  }

  get busy() {
    return this.#call !== null;
  }

  /** Age of the numbers on the page in seconds, or null if there are none. */
  get age() {
    if (!this.#received) return null;
    const { serverAge, wall, steady } = this.#received;
    // The steady clock can stand still while a computer sleeps, and the wall clock can be set back.
    const elapsed = Math.max(Date.now() - wall, performance.now() - steady, 0);
    return serverAge + elapsed / 1000;
  }

  get stale() {
    return this.age !== null && (this.#failures > 0 || this.age >= STALE_AFTER_S);
  }

  start(key) {
    this.stop();
    this.#key = key;
    this.paused = false;
    this.refresh();
  }

  stop() {
    this.#halt();
    this.#key = null;
    this.#received = null;
    this.#failures = 0;
    this.error = "";
  }

  setPaused(paused) {
    this.paused = paused;
    if (paused) this.#halt();
    else this.refresh();
    this.#onChange();
  }

  #halt() {
    clearTimeout(this.#timer);
    this.nextTryAt = null;
    this.#call?.abort();
    this.#call = null;
  }

  async refresh() {
    if (this.#key === null || this.#call) return;
    clearTimeout(this.#timer);
    this.nextTryAt = null;
    const call = new AbortController();
    this.#call = call;
    const timeout = setTimeout(() => call.abort(), TIMEOUT_MS);
    let failure = "";
    try {
      await this.#fetch(call);
    } catch (error) {
      if (this.#call !== call) return;
      if (error instanceof KeyRefused) {
        this.stop();
        this.#onRefused(error.message);
        return;
      }
      failure = call.signal.aborted ? "The service did not answer in time." : error.message;
    } finally {
      clearTimeout(timeout);
    }
    if (this.#call !== call) return;
    this.#call = null;
    this.error = failure;
    this.#failures = failure ? this.#failures + 1 : 0;
    if (!this.paused && !document.hidden) {
      const wait = Math.min(POLL_MS * 2 ** this.#failures, MAX_BACKOFF_MS);
      this.nextTryAt = Date.now() + wait;
      this.#timer = setTimeout(() => this.refresh(), wait);
    }
    this.#onChange();
  }

  async #fetch(call) {
    let response;
    try {
      response = await request("/api/status", this.#key, { signal: call.signal });
    } catch {
      throw new Error("The service cannot be reached.");
    }
    if (response.status === 401 || response.status === 403) {
      throw new KeyRefused(await errorMessage(response));
    }
    if (!response.ok) throw new Error(await errorMessage(response));
    let report;
    try {
      report = await response.json();
    } catch {
      throw new Error("The service sent an answer that this page cannot read.");
    }
    if (this.#call !== call) return;
    try {
      this.#onReport(report);
    } catch {
      throw new Error("The service sent an answer that this page cannot read.");
    }
    const serverAge = Number.isFinite(report.report_age_s) ? Math.max(report.report_age_s, 0) : 0;
    this.#received = { serverAge, wall: Date.now(), steady: performance.now() };
  }
}
