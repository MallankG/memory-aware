"""Gate G2: no connection to another machine while the service works."""

import ipaddress
import time

from e2e.service import LONG_TASK, REPLY_S, StartService


def test_g2_offline_the_service_talks_to_this_machine_only(start: StartService, chat: str) -> None:
    service = start()
    stream = service.stream(chat, LONG_TASK, 200)
    seen = set[str]()
    deadline = time.monotonic() + REPLY_S
    while stream.is_alive() and time.monotonic() < deadline:
        for process in service.child.members():
            seen |= {c.raddr.ip for c in process.net_connections("inet") if c.raddr}
        time.sleep(0.05)
    assert stream.wait_end(REPLY_S).complete
    assert seen, "at least the connection of this test"
    assert all(ipaddress.ip_address(address).is_loopback for address in seen), seen
