# `nerd run drop`

`drop` sets the `to_drop` flag on sequencing samples. Samples with
`to_drop = 1` are left out of downstream steps such as `mut_count` and
`probe_timecourse` (unless those steps ask for dropped samples).

Full key reference: [reference/drop.md](../reference/drop.md) (generated from the spec).
Run `nerd run drop CONFIG --dry-run` to see which names are found before anything changes.

```yaml
drop:
  samples: [sample_A, sample_B]   # inline names; or samples_file: drop.yaml
  to_drop: 1                      # 1 = drop (default), 0 = keep
  on_missing: warn                # warn (default) | error | ignore
  replace_selection: false        # default; see below
```

## Only the listed samples change

By default `drop` updates only the samples it lists. Samples dropped by an
earlier run stay dropped, and `to_drop: 0` with a list of names un-drops just
those samples.

To treat the list as the complete selection, set `replace_selection: true`.
Every sample that is not listed is then reset to `to_drop = 0`, and the run
reports how many were reset (`counts.reset`, and the
"Samples changed to to_drop=0 (not listed)" line in `drop_summary.txt`).

!!! warning "Behaviour change"
    Earlier versions always reset every unlisted sample to `to_drop = 0`.
    Configs that relied on that must now set `replace_selection: true`.

## Missing samples

Names that are not in `sequencing_samples` are listed in
`samples_not_found.txt`. With `on_missing: error` the run fails and nothing
is changed.

`samples_file` names one or more YAML files (relative to the config) that
list sample names. The old keys `sample_name`, `sample_names`,
`samples_yaml`, `samples_config`, `config`, `config_path` and `yaml` are
errors that name `samples` or `samples_file`.
