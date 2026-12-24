"""Deletes data of the current user. Run by the uninstallers, only when the user asks.

python user_data.py show | models | all
"""

import shutil
import sys
from contextlib import suppress
from pathlib import Path

from engine_app.contracts.platform import AppPaths
from engine_app.platforms.common.directories import APP_NAME, standard_paths


def delete(folder: Path) -> None:
    if folder.is_symlink():
        # Somebody put the files elsewhere on purpose. Only the link is ours.
        print(f"Removed the link {folder}. The files in {folder.resolve()} are kept.")
        folder.unlink()
    elif folder.exists():
        shutil.rmtree(folder)
        print(f"Deleted {folder}")
    if folder.parent.name == APP_NAME:
        with suppress(OSError):  # Not empty, or already gone.
            folder.parent.rmdir()


def main(what: str, paths: AppPaths) -> int:
    folders = {
        "models": [paths.models],
        "all": [paths.models, paths.data, paths.config, paths.logs],
    }
    if what == "show":
        kept = [folder for folder in dict.fromkeys(folders["all"]) if folder.exists()]
        if kept:
            print("These folders are kept:", *kept, sep="\n  ")
        return 0
    if what not in folders:
        print(__doc__, file=sys.stderr)
        return 2
    for folder in folders[what]:
        delete(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main(" ".join(sys.argv[1:]), standard_paths()))
