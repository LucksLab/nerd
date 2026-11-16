# `nerd run nmr_kinetic_fit`

`nmr_kinetic_fit` is the single public workflow for fitting NMR degradation
and adduction kinetics after reactions and traces have been registered with
`nmr_create`.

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
  nmr_reactions: [1, 2]   # optional; default: every reaction of the fit type
```

Fits read the absolute trace paths that `nmr_create` stored, so a fit config
names no paths (`search_roots` is no longer accepted).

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

Artifacts are written beneath
`<output_dir>/<label>/nmr_kinetic_fit/`, and fit records are stored in
`nmr_fit_runs` and `nmr_fit_params`.
