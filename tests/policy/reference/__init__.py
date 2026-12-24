"""TEST ONLY. The policy as WP-02 wrote it, before it remembered any price.

It is slow and simple. test_policy_same_decisions.py compares every plan of the real policy with
the one from here. Change it only together with the rules of PRD section 8, never for speed.
"""

from .planner import decide

__all__ = ["decide"]
