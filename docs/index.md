# nerd

nerd (**N**ucleic acid **E**nergetics from **R**eactivity **D**ata) turns
chemical probing and NMR data into nucleotide-level kinetics and
energetics. It keeps an experiment's samples, settings and fits together in
one folder, sends the slow work to Quest, and lets you review every fit in a
web app or the Terminal.

## Quick Start

**1. Install** (on a Mac or Linux computer; no Python, git or virtual
environment needed):

```bash
curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
```

**2. Start the web app and set up, once per computer.** In a new Terminal
window (so it finds the `nerd` command the installer added):

```bash
nerd ui
```

There is nothing else to install or run first.

The web app opens on its first-run screens: who you are, the lab's shared
folder in your Dropbox, and your Quest connection. For Quest it adds an SSH
alias, asks you to log in once in the Terminal (`ssh quest`, with your
password and Duo), and **tests the connection**: don't go on until it says
*Connected*. See [Set up](howto/setup.md).

**3. Run an experiment** in the web app:
[Import samples](howto/import-samples.md), then
[Count mutations](howto/mut-count.md) on Quest, then
[Fit timecourses](howto/timecourse.md).

**Prefer the Terminal?** Everything has a command, and assistants such as
Claude Code can drive it: `nerd setup`, then check Quest with
`nerd executor test quest` ([Set up in the Terminal](howto/setup.md#set-up-in-the-terminal-instead)).
Each how-to page gives the web app and the Terminal side by side.

Working on Quest itself, with no Mac in the loop? See
[Set up › On a Quest login node](howto/setup.md#on-a-quest-login-node).
To try every step on example data first, see the
[demo walkthrough](https://github.com/LucksLab/nerd#try-the-demo) in the README.

## The steps

| Step | What it does | Makes one result per | How-to | Concept |
|---|---|---|---|---|
| `nerd create` | Imports samples, reaction groups and NMR reactions | (inputs, not results) | [Import samples](howto/import-samples.md) | [Experiments, stores and settings](concepts/experiments.md) |
| `mut_count` | Counts mutations with ShapeMapper | sample | [Count mutations](howto/mut-count.md) | [Mutation counting](concepts/mutation-counting.md) |
| `timecourse` | Fits k<sub>obs</sub> per site over reaction time | reaction group | [Fit timecourses](howto/timecourse.md) | [Timecourse model](concepts/timecourse-model.md) |
| `nmr_kinetic_fit` | Fits NMR degradation or adduction kinetics | NMR reaction | [Fit NMR kinetics](howto/nmr-kinetics.md) | [NMR kinetics models](concepts/nmr-models.md) |
| `tempgrad` | Fits Arrhenius or two-state melt models across temperatures | series | [Fit temperature series](howto/tempgrad.md) | [Temperature-series models](concepts/tempgrad-models.md) |

Then [query and export the results](howto/query-export.md). Every result is
versioned and traces back to what it used; see
[Results and versions](concepts/results.md).

## How these pages are organized

- **How-to** pages each do one job, in the order you do them, with the web
  app and the Terminal side by side.
- **Concepts** explain how nerd and its models work: read them when you want
  to know why.
- **Reference** lists every command, key, file, check and output. The
  workflow keys pages are generated from nerd's own specs, so they are
  always complete.

## Links

- [GitHub repository](https://github.com/luckslab/nerd)
- [Issue tracker](https://github.com/luckslab/nerd/issues)
- [Changelog](https://github.com/luckslab/nerd/blob/main/CHANGELOG.md)
- [License](https://github.com/luckslab/nerd/blob/main/LICENSE.md)
