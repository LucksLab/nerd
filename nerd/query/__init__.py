"""Read-only SQL over a project (``nerd query``).

* :mod:`nerd.query.sql`: the guarded read-only runner. The connection it
  runs on comes from :func:`nerd.read.open_project_reader`, which reads the
  inputs store and every results file; the rest of the read layer (views,
  status, export, schema) lives in :mod:`nerd.read`.
"""
