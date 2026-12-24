from collections.abc import Iterator

import pytest
from catalog.support import Hub, running_hub


@pytest.fixture
def hub() -> Iterator[Hub]:
    with running_hub() as server:
        yield server
