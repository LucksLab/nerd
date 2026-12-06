# `nerd run nmr_kinetic_fit`

`nmr_kinetic_fit` is the single public workflow for fitting NMR degradation
and adduction kinetics after reactions and traces have been imported (the
[`nmr_create:` block](nmr_create.md) of a create config). It makes one
nmr_kinetic_fit result per reaction in your results file
(`.nerd/results/<netid>.sqlite`).

Full key reference: [reference/nmr_kinetic_fit.md](../reference/nmr_kinetic_fit.md) (generated from the spec).

```bash
nerd run nmr_kinetic_fit PATH/TO/config.yaml
nerd run nmr_kinetic_fit PATH/TO/config.yaml --dry-run   # list the reactions it would fit
```

## Configuration

Select exactly one fit family with `fit_type`.

```yaml
run:
  label: nmr_fit

nmr_kinetic_fit:
  fit_type: degradation  # or adduction
  # optional; nmr_ IDs or kinetic data folders. Default: every reaction of the fit type
  nmr_reactions: [dms_schwalbe_25C_rep1, dms_schwalbe_25C_rep2]
```

Fits read the trace paths stored by the import, so a fit config names no
paths (`search_roots` is no longer accepted).

For degradation, the default plugin is `lmfit_deg` and each reaction needs a
registered `decay_trace`. For adduction, the default plugin is
`ode_lsq_ntp_add` and each reaction needs registered `peak_trace` and
`dms_trace` inputs. Both fit families accept `plugin`, `plugin_options`,
`trace_roles`, `species` and (adduction) `substrates` inside the unified
block. `lmfit_deg` takes no `plugin_options`; `ode_lsq_ntp_add` takes
`k_add_init`, `k_deg_init` and `S_factor`. The old keys `reaction_ids`,
`reactions` and `select` are errors that name `nmr_reactions`, and
`fit_params` (which no plugin read) is an error that points at
`plugin_options`.

`missing_only: true` fits only reactions without an nmr_kinetic_fit result
yet (from anyone, or from `owner`). Fitting a reaction again with other
settings makes a new version of its result; an identical config with
unchanged traces is a cache hit, and `force: true` makes a new version anyway.

Each run directory, `outputs/<label>/nmr_kinetic_fit/nmr_kinetic_fit_<time>__cfg-<hash>/`,
holds `qc.json` and `report.html`. `v_nmr_rates` shows each reaction's most
recent usable fit (`k_value`, `k_error`, `k_units`: 1/s for degradation,
1/(M·s) for adduction), and `nerd export nmr_kinetic_fit` writes it as CSV.
