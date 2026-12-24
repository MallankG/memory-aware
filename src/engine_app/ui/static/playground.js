// Sends one message and shows the reply as it arrives.

import { byId, isBlocked, setBlocked, setText } from "./dom.js";
import { cleanKey, errorMessage, request } from "./poller.js";
import { SseParser } from "./sse.js";

/** The reply ended early. The message says why. */
class Interrupted extends Error {}

export class Playground {
  #fallbackKey;
  #explain;
  #call = null;

  /** `fallbackKey()` is used when the key field is empty. `explain(code)` gives plain words. */
  constructor({ fallbackKey, explain }) {
    this.#fallbackKey = fallbackKey;
    this.#explain = explain;
    byId("chat-form").addEventListener("submit", (event) => {
      event.preventDefault();
      if (!isBlocked(byId("send"))) this.#send();
    });
    byId("stop").addEventListener("click", () => this.#call?.abort());
  }

  #refuse(field, text) {
    setText(byId("chat-error"), text);
    byId(field).setAttribute("aria-invalid", "true");
    byId(field).focus();
  }

  async #send() {
    setText(byId("chat-error"), "");
    for (const id of ["chat-key", "chat-message"]) byId(id).removeAttribute("aria-invalid");
    const typed = byId("chat-key").value;
    const key = typed.trim() ? cleanKey(typed) : this.#fallbackKey();
    if (!key) {
      return this.#refuse("chat-key", typed.trim() ? "This key has characters that no key has." : "Enter a key first.");
    }
    const message = byId("chat-message").value;
    if (!message.trim()) return this.#refuse("chat-message", "Enter a message first.");

    const call = new AbortController();
    this.#call = call;
    this.#running(true);
    const text = document.createTextNode("");
    byId("reply").replaceChildren(text);
    byId("reply-id").hidden = true;
    this.#state("Sending", "busy");
    try {
      const finish = await this.#stream(call.signal, key, message, text);
      if (finish === "length") this.#state("Complete, but cut off at the reply limit.", "done");
      else this.#state("Complete.", "done");
    } catch (error) {
      let why = "The connection was lost.";
      if (call.signal.aborted) why = "You stopped it.";
      else if (error instanceof Interrupted) why = error.message;
      this.#state(`Incomplete. ${why}${text.data ? "" : " No text arrived."}`, "incomplete");
    } finally {
      call.abort();
      this.#call = null;
      this.#running(false);
    }
  }

  #running(running) {
    setBlocked(byId("send"), running);
    setBlocked(byId("stop"), !running);
  }

  #state(text, kind) {
    byId("reply-state").dataset.kind = kind;
    byId("reply").dataset.kind = kind;
    setText(byId("reply-state"), text);
  }

  async #model(signal, key) {
    const typed = byId("chat-model").value.trim();
    if (typed) return typed;
    const response = await request("/v1/models", key, { signal });
    if (!response.ok) throw new Interrupted(await errorMessage(response));
    const { data } = await response.json();
    if (!data?.length) throw new Interrupted("No model is loaded.");
    return data[0].id;
  }

  async #stream(signal, key, message, text) {
    const model = await this.#model(signal, key);
    const id = `ui-${crypto.randomUUID()}`;
    const response = await request("/v1/chat/completions", key, {
      method: "POST",
      signal,
      headers: { "Content-Type": "application/json", "X-Queue-Events": "1", "X-Request-ID": id },
      body: JSON.stringify({ model, messages: [{ role: "user", content: message }], stream: true }),
    });
    if (!response.ok) throw new Interrupted(await errorMessage(response));
    setText(byId("reply-id"), `Model ${model}, request ID ${id}`);
    byId("reply-id").hidden = false;

    const parser = new SseParser();
    const reader = response.body.getReader();
    let finish = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) throw new Interrupted("The connection closed before the reply ended.");
      for (const item of parser.feed(value)) {
        if (item.comment !== undefined) {
          this.#waiting(item.comment);
          continue;
        }
        if (item.data === "[DONE]") return finish;
        const choice = this.#read(item.data).choices?.[0];
        if (choice?.delta?.content) {
          text.appendData(choice.delta.content);
          this.#state("Writing", "busy");
        }
        finish = choice?.finish_reason ?? finish;
      }
    }
  }

  #read(data) {
    let frame;
    try {
      frame = JSON.parse(data);
    } catch {
      frame = null;
    }
    if (frame === null || typeof frame !== "object") {
      throw new Interrupted("The service sent something that this page cannot read.");
    }
    if (frame.error) throw new Interrupted(String(frame.error.message ?? frame.error.code));
    return frame;
  }

  #waiting(comment) {
    if (!/^queued\b/.test(comment)) return;
    const code = /\breason=(\S+)/.exec(comment)?.[1];
    const why = code ? this.#explain(code) : "";
    this.#state(/^Waiting/.test(why) ? why : `Waiting in the queue. ${why}`.trim(), "busy");
  }
}
