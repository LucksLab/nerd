"""nerd's local web API, served under ``/api`` (wave 4.5b, B3).

The contract is ``docs/design/ui-handoff-v7.md`` §4. Every route is a thin
layer over :mod:`nerd.services`: it resolves the experiment, calls one
service and returns its JSON. No scientific logic lives here.

Layout:

* :mod:`nerd.api.app`: ``create_app()``, the error mapping and the static UI.
* :mod:`nerd.api.deps`: resolving ``{e}`` to an experiment folder, and who you are.
* :mod:`nerd.api.routes`: one router module per area. Each module's
  docstring lists the §4 rows it owns, so parallel work does not overlap.
"""

from nerd.api.app import create_app

__all__ = ["create_app"]
