"""Reads signing identities from the environment. They are names, never keys or passwords.

Every key stays in the keychain, the certificate store or the GPG agent of the build machine.

| System  | Variable                        | Holds                                              |
| ------- | ------------------------------- | -------------------------------------------------- |
| macOS   | ENGINE_SIGN_APPLICATION         | Name of the "Developer ID Application" certificate |
|         | ENGINE_SIGN_INSTALLER           | Name of the "Developer ID Installer" certificate   |
|         | ENGINE_NOTARY_PROFILE           | Profile made by `xcrun notarytool store-credentials` |
| Windows | ENGINE_SIGN_CERTIFICATE         | SHA-1 thumbprint of the certificate                |
|         | ENGINE_SIGN_TIMESTAMP_URL       | Timestamp server of the certificate's issuer       |
| Linux   | ENGINE_SIGN_GPG_KEY             | Fingerprint of the GPG key                         |
"""

import os
from collections.abc import Mapping

VARIABLES = {
    "darwin": ("ENGINE_SIGN_APPLICATION", "ENGINE_SIGN_INSTALLER", "ENGINE_NOTARY_PROFILE"),
    "win32": ("ENGINE_SIGN_CERTIFICATE", "ENGINE_SIGN_TIMESTAMP_URL"),
    "linux": ("ENGINE_SIGN_GPG_KEY",),
}


class SigningProblem(Exception):
    """The message never holds a value."""


def identities(system: str, environment: Mapping[str, str] = os.environ) -> tuple[str, ...] | None:
    """All values for this system, or None if none is set. A half-signed package is refused."""
    names = VARIABLES[system]
    missing = [name for name in names if not environment.get(name)]
    if len(missing) == len(names):
        return None
    if missing:
        raise SigningProblem(f"Signing needs also: {', '.join(missing)}")
    return tuple(environment[name] for name in names)
