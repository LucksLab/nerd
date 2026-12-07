"""Settings at three levels: lab, user and experiment.

==========  ==============================  ==========================================
Level       File                            Holds
==========  ==============================  ==========================================
lab         ``<lab folder>/lab.toml``       shared executor fields, ``[defaults]``,
                                            ``[qc]`` thresholds; plus ``registry/``
                                            and ``saved/`` in the same folder
user        ``$NERD_CONFIG`` or             name and NetID, the joined lab, personal
            ``~/.config/nerd/config.toml``  executor fields, recent experiments
experiment  ``.nerd/experiment.toml``       name, owner, experiment_id, paths, and
                                            experiment-only overrides
==========  ==============================  ==========================================

Precedence, most specific first: flag, env, experiment, user, lab, preset
(:mod:`nerd.settings.resolve`). Modules:

* :mod:`~nerd.settings.user` and :mod:`~nerd.settings.lab` load and
  validate the two new files;
* :mod:`~nerd.settings.resolve` merges the layers and tracks each value's
  source, and fills ``{user}``;
* :mod:`~nerd.settings.registry` reads and writes lab registry entries;
* :mod:`~nerd.settings.services` is what each command does;
  :mod:`~nerd.settings.commands` is the CLI on top of it;
* :mod:`~nerd.settings.tomlio` writes TOML atomically.

This package is imported by :mod:`nerd.project`, so this module imports
nothing itself.
"""
