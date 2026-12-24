import sys
from pathlib import Path

SCRIPTS = Path(__file__).parents[2] / "packaging"

# The build scripts are not an installed package. They import each other as plain files.
for folder in (SCRIPTS, SCRIPTS / "common"):
    sys.path.append(str(folder))
