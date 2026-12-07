# Entry files: constructs, buffers and sequencing runs

An entry file holds one construct, buffer or sequencing run, so you can
move them between experiments, labs and nerd versions in bulk instead of
typing each one. The extension says what it is:

| File | Holds | Imported into |
| --- | --- | --- |
| `NAME.construct` | a construct, with its numbering | the experiment and the lab registry |
| `NAME.buffer` | a buffer | the experiment and the lab registry |
| `NAME.seqrun` | a sequencing run | the experiment and the lab registry |

```bash
# Write them: from a nerd 0.2 nerd.sqlite, a 0.3 inputs.sqlite, this experiment or the lab
nerd export entries --from-db OLD/.nerd/nerd.sqlite -o entries/
nerd export entries -o entries/ --kind construct --name HIV_wt,DEL14
nerd export entries --lab -o lab-entries/   # constructs, buffers and sequencing runs

# Read them: into this experiment (and the lab), or into the lab alone
nerd create entries entries/ --dry-run
nerd create entries entries/HIV_wt.construct entries/HIV_pH6.4.buffer
nerd lab import entries/ --dry-run
```

In the web app, **New samples › Fill details › ⇪ From files…** stages the
entries of a folder (or files) in the draft, as if each was typed in its
form; they are created with the samples when you import.

## The format

Each file is a small YAML mapping, with the keys of the create config's
`constructs:`, `buffers:` and `sequencing_runs:` rows ([create](create.md)).
Comments are allowed. `nerd export entries` writes a header comment saying
where the entry came from.

```yaml
# HIV_wt.construct
name: HIV_wt
disp_name: HIV_wt
family: HIV-1_TAR
version: '1'
sequence: ggcacctcataacataacTAACCAGATCTGAGCCTGGGAGCTCTCTGGAATCCactaacctcactcacaatc
sites: -18..-1,1..54
regions: '000000000000000000111111111111111111111111111111111112222222222222222222'
```

```yaml
# HIV_pH6.4.buffer
name: HIV_pH6.4
disp_name: HIV_pH6.4
ph: 6.4
composition: 150 mM bis-tris, 25 mM NaCl
```

```yaml
# 260904_VH01990.seqrun
run_name: 260904_VH01990
date: '260904'
sequencer: NextSeq
run_manager: EKC
```

An optional `kind:` key must agree with the extension.

### Construct numbering

A construct's numbering is one site number and one region per base, in
sequence order:

- `sites` lists the site numbers as ranges, gaps kept: `-18..-1,15..44,46..69`
  is a construct whose target starts at 15 and skips site 45 (a deletion).
- `regions` has one digit per base: `0` the 5' primer, `1` the target, `2`
  the 3' primer/RT site.

Site numbers must increase along the sequence: nerd writes ShapeMapper's
reference in site order. To keep a parent's numbering around an inserted
base, shift the sites on one side of it (0.2 allowed an out-of-order number
such as 99 between 25 and 26; 0.3 refuses it).

Leave both out to number the bases 1..N from the sequence's case (lowercase
primers, UPPERCASE target). Instead of `sites` and `regions`, `nt_info: FILE.csv`
names a CSV with `site`, `base` and `base_region` columns (relative to the
entry file). Every base must match the sequence.

`nerd export entries` always writes the numbering out, so a construct keeps
the numbering it had in the old database. One whose stored bases do not
match its sequence is skipped with a message naming the first mismatch.

## Checks

Entries are read as an import reads them. A construct's ID comes from its
sequence, a buffer's from its name and a sequencing run's from its run
name, so one the lab (or the experiment) already has with other content
(another name, pH, composition, site numbering, date, sequencer or run
manager) is an error naming the file, and nothing is imported. One it
has identically is simply used. `nerd create entries` and `nerd lab import`
are all or nothing; the web app stages each file on its own and lists the
files it could not stage.

## Options

`nerd export entries`

| Option | Meaning |
| --- | --- |
| `-o`, `--output DIR` | Folder to write into (made if missing). Required. |
| `--from-db PATH` | A nerd 0.2 `nerd.sqlite` or a 0.3 `inputs.sqlite`. Default: this experiment's inputs store. |
| `--lab` | The lab registry's constructs, buffers and sequencing runs. |
| `--kind K[,K]` | `construct`, `buffer`, `seqrun` (default: all). |
| `--name A,B` | Only these names, disp_names or run names. |
| `--force` | Replace files that already exist (default: leave them and say so). |
| `--json` | One JSON result. |

`nerd create entries FILE_OR_FOLDER...` takes `--dry-run`, `--label`,
`--experiment` and `--json`. `nerd lab import FILE_OR_FOLDER...` takes
`--dry-run`, `--lab` and `--json`.
