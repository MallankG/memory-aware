// Server-sent events from raw bytes, split anywhere, also inside a character or a line ending.

export class SseParser {
  #decoder = new TextDecoder();
  #line = "";
  #data = [];
  #event = "";
  #skipNewline = false;

  /** Returns the comments and events completed by these bytes, in order. */
  feed(bytes) {
    const found = [];
    for (const part of this.#decoder.decode(bytes, { stream: true }).split(/(\r\n|\r|\n)/)) {
      if (part === "") continue;
      const wasReturn = this.#skipNewline;
      this.#skipNewline = false;
      if (part !== "\n" && part !== "\r" && part !== "\r\n") {
        this.#line += part;
        continue;
      }
      // The second half of a CRLF that was split between two chunks.
      if (part === "\n" && wasReturn) continue;
      this.#skipNewline = part === "\r";
      this.#endLine(found);
    }
    return found;
  }

  #endLine(found) {
    const line = this.#line;
    this.#line = "";
    if (line === "") {
      if (this.#data.length) found.push({ event: this.#event, data: this.#data.join("\n") });
      this.#data = [];
      this.#event = "";
      return;
    }
    const colon = line.indexOf(":");
    const name = colon < 0 ? line : line.slice(0, colon);
    const value = colon < 0 ? "" : line.slice(colon + 1).replace(/^ /, "");
    if (colon === 0) found.push({ comment: value });
    else if (name === "data") this.#data.push(value);
    else if (name === "event") this.#event = value;
  }
}
