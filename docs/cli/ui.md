# nerd ui

`nerd ui` serves nerd's local web app: the web UI at `/` and the web API
under `/api`. One server covers every experiment you have opened on this
computer. The how-to pages, starting with
[Import samples](../howto/import-samples.md), show each step in the web app.

```bash
nerd ui                          # inside an experiment: opens it first
nerd ui --experiment ~/Dropbox/EKC/EKC.07.00.001
nerd ui --port 8500 --no-browser
```

| Option | Default | Meaning |
|---|---|---|
| `--experiment PATH`, `-e` | the experiment you are in, if any | Open this experiment first (as `nerd experiment open`), so it is in the list. |
| `--port` | `8424` | Port to serve on. A port in use is an error; choose another. |
| `--host` | `127.0.0.1` | Address to bind. The server acts as you, on your files: keep it local. |
| `--no-browser` | off | Do not open a browser tab. |

The API's interactive docs are at `http://127.0.0.1:8424/api/docs`.
`nerd webui` (the sample-sheet builder and the 0.2 browsers) is unchanged.

## The API

The routes and their response shapes are in the OpenAPI document the
server publishes: browse them at `/api/docs`, or read `/api/openapi.json`.
The contract is §4 of
[docs/design/ui-handoff-v7.md](https://github.com/LucksLab/nerd/blob/main/docs/design/ui-handoff-v7.md).

- `{e}` in a path is an experiment's `exp_` ID. The server only reaches the
  experiments listed in your user config (`[[recent_experiments]]`).
- An error is `{error, hint, type}`: 403 when only the owner may do it, 404
  for no such experiment, result or task, 409 when another writer holds a
  file, 400 for any other mistake.
- `POST /api/experiments/{e}/run` takes what `nerd run STEP` takes
  (`step`, `subjects`, `set`, `uses`, `exclude`, `outliers`, `executor`,
  `force`, `dry_run`). A dry run answers with the selection, the commands
  and the equivalent `nerd run` line. A real run answers with its task ID
  as soon as the task is recorded; the run goes on in the server, and its
  messages go to `outputs/run_logs/<task_id>.log`.
- `GET /api/experiments/{e}/events` is a stream of Server-Sent Events: task
  changes, new results and `tree` (progress changed). It only reads the
  store files, so it never holds a writer's lease.
- `POST /api/executors/{name}/check` is a quick SSH check: connect and list
  the remote base folder, in at most 10 seconds. `nerd executor test NAME`
  checks more.
