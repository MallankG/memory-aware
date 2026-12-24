"""Changes the key file from a separate process: python -m gateway.auth.key_process ROOT CMD..."""

import sys
from pathlib import Path

from config.private_platform import PrivatePlatform

from engine_app.contracts.enums import ServiceClass
from engine_app.gateway.auth.store import KeyStore


def main(root: str, command: str, *names: str) -> None:
    store = KeyStore(PrivatePlatform(Path(root)))
    for name in names:
        if command == "create":
            store.create(name, ServiceClass.NORMAL)
        else:
            store.revoke(name)


if __name__ == "__main__":
    main(*sys.argv[1:])
