# doctor

`nerd doctor` checks that an experiment is ready to run, in one pass:

```bash
nerd doctor                       # everything, including SSH connections
nerd doctor --offline             # skip every check that connects over SSH
nerd doctor 04_run_mutcounts/mutcount_1.yaml --profile quest
nerd doctor --json
```

| Section | What is checked |
|---|---|
| settings | Your user config is valid and names you (`nerd setup`), and the lab it joined has a valid `lab.toml` (`nerd lab join`). Skipped, not failed, when you have not set either up. A joined lab folder that is missing or unreadable (not synced yet) is a warning; an invalid `lab.toml` fails. |
| experiment | `.nerd/experiment.toml` is found (from the working directory or `--experiment`) and valid. |
| stores | The inputs store (`.nerd/inputs.sqlite`) exists, opens read-only and belongs to this experiment; each person's results file (`.nerd/results/<netid>.sqlite`) is listed with its owner. No results file yet is a skip. A file in `.nerd/results/` that is not read (such as a Dropbox conflicted copy) is a warning. A 0.2 database (`.nerd/nerd.sqlite`) fails: nerd 0.3 does not read or migrate it, so create a new experiment and import its inputs again. |
| executors | Every executor profile in `experiment.toml`. `local` passes; `slurm` needs `sbatch`, `squeue`, `sacct` and `scancel`; `ssh_slurm` must accept an SSH connection (BatchMode, 10 s timeout) and then have the Slurm commands. |
| configs | Each `CONFIG` argument is validated as `nerd config validate` would. |
| shapemapper | For every `mut_count` config in the experiment (or passed in) that uses ShapeMapper: the native binary and its `--version`, or the container runtime, architecture and image. Configs that resolve to the same host and tool are checked once. |
| r | If a config selects `r_integration`, `arrhenius_r` or `arrhenius_r_bayesian`: `Rscript` resolves (`engine_options.rscript_bin`, then `NERD_RSCRIPT_BIN`/`NERD_RSCRIPT`, then `Rscript`) and has the packages the engine loads: `jsonlite` and `nlme`; `jsonlite`; `jsonlite`, `brms` and `posterior`. |
| fastqs | Every sample in the inputs store, grouped by (source, directory). Local files must exist; `remote_hpc:<alias>` directories are listed over SSH in one call each. |
| extras | Whether `fastapi` and `uvicorn` (the `webui` extra) are installed. |

Configs are found by walking the experiment root, skipping hidden directories
and the output directory; YAML files that are not nerd configs are ignored.

Each line is `OK`, `WARN`, `FAIL` or `SKIP`, with a hint for warnings and
failures. Skipped checks (no R engine selected, `--offline`) do not affect
the result.

| Option | Meaning |
|---|---|
| `--offline` | Skip SSH: `ssh_slurm` profiles, ShapeMapper on remote hosts and remote FASTQs. |
| `--profile`, `-p` | Check only this executor profile, and inspect ShapeMapper on it. |
| `--experiment` | Choose the experiment, as for other commands. |
| `--json` | Only the JSON report on stdout: `status`, `counts` and `checks`. |

Exit codes follow the QC convention: 0 everything passed, 3 warnings only,
1 at least one failure.

`nerd plugin doctor shapemapper CONFIG` still checks one ShapeMapper config
in detail. The former hidden alias `nerd doctor CONFIG` is now this command,
which validates `CONFIG` and runs the experiment checks around it.
