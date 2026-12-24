"""Small kernel text files. Anything missing or unreadable gives None, never zero."""

from pathlib import Path


class KernelFiles:
    """Absolute kernel paths such as /proc/meminfo, read below `root`.

    Tests point `root` at a folder with recorded files, so they run on every system.
    """

    def __init__(self, root: Path = Path("/")) -> None:
        self._root = root

    def text(self, path: str) -> str | None:
        try:
            data = (self._root / path.lstrip("/")).read_bytes()
        except OSError:
            return None
        # Folder names can hold any bytes, and must survive being used as a path again.
        return data.decode("utf-8", errors="surrogateescape")

    def number(self, path: str) -> int | None:
        """The only number in a file. None for "max", the kernel's word for no limit."""
        return _number(self.text(path))

    def table(self, path: str) -> dict[str, int]:
        """Lines like `name 12` or `Name: 12 kB`. Sizes in kB are returned as bytes."""
        found = {}
        for line in (self.text(path) or "").splitlines():
            name, _, rest = line.replace(":", " ", 1).partition(" ")
            value, _, unit = rest.strip().partition(" ")
            if (number := _number(value)) is not None and unit in ("", "kB"):
                found[name] = number * 1024 if unit else number
        return found


def _number(text: str | None) -> int | None:
    text = (text or "").strip()
    return int(text) if text.isascii() and text.isdigit() else None
