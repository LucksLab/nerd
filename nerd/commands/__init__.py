"""The nerd command modules, one per command group; ``nerd.cli`` assembles them into ``app``.

Each command parses its flags, calls the service layer (:mod:`nerd.services`)
or the task and read layers, and prints. None of them holds logic the web UI
or the shell would need again.
"""
