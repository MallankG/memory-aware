// Page building helpers. Everything goes in as text, never as HTML.

export const byId = (id) => document.getElementById(id);

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Writes only real changes, so text selection and screen readers are left alone. */
export function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

/** Unlike `disabled`, this keeps focus on the button. Click handlers must check it. */
export function setBlocked(button, blocked) {
  button.setAttribute("aria-disabled", String(blocked));
}

export const isBlocked = (button) => button.getAttribute("aria-disabled") === "true";

let sentences = [];

/** Tells screen readers. Callers use it for changes of state only. */
export function announce(text) {
  // Changes that arrive together are read together, not one instead of the other.
  if (sentences.push(text) > 1) return;
  setTimeout(() => {
    setText(byId("announcer"), sentences.join(" "));
    sentences = [];
  }, 50);
}

/**
 * Makes the children of `parent` match `items`, reusing the node of each key.
 *
 * A node in use (focused, or `inUse` says so) is never moved or removed. If its item is gone,
 * `retire` marks it and it stays until a later call finds it unused.
 */
export function syncList(parent, items, { key, create, update, retire, inUse = () => false }) {
  const busy = (node) => node.contains(document.activeElement) || inUse(node.dataset.key);
  const old = new Map([...parent.children].map((node) => [node.dataset.key, node]));
  const wanted = items.map((item) => {
    const id = String(key(item));
    let node = old.get(id);
    if (node) {
      old.delete(id);
    } else {
      node = create(item);
      node.dataset.key = id;
    }
    update(node, item);
    return node;
  });
  for (const node of old.values()) {
    if (!busy(node)) {
      node.remove();
      continue;
    }
    retire(node);
    wanted.splice([...parent.children].indexOf(node), 0, node);
  }
  if (wanted.every((node, index) => parent.children[index] === node)) return;
  // Moving a node drops its focus, so the others are placed around the one in use.
  const pivot = wanted.findIndex((node) => node.isConnected && busy(node));
  wanted.forEach((node, index) => {
    if (index < pivot) parent.insertBefore(node, wanted[pivot]);
    else if (index > pivot) parent.append(node);
  });
}
