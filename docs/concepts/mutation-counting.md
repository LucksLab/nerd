# Mutation counting

Timecourse and temperature fits rely on accurate per-nucleotide
reactivities. The `mut_count` step measures them from sequencing reads.

## From adducts to mutation rates

A chemical probe such as DMS leaves adducts on exposed nucleotides. During
reverse transcription an adduct makes the enzyme either stop or misread the
base:

- **RT-MaP** (mutational profiling) counts the mismatches and deletions the
  adducts introduce. This is what nerd supports, through ShapeMapper 2.
- **RT-stop** counts cDNA truncations. nerd does not support it yet.
- **Direct RNA detection** (for example Nanopore) would read modifications
  without reverse transcription; the step is built so another counting tool
  can be added beside ShapeMapper.

nerd does not compute reactivities itself. It runs ShapeMapper on each
sample's reads (merging read pairs, aligning them to the construct, counting
mutations per site) and records the profile ShapeMapper writes: for each
site, the mutation rate (`fmod`) and read depth, as the value type
`modrate` (and `GAmodrate` when ShapeMapper writes one). A timecourse fits
one of these value types against reaction time.

Each mut_count result also records read-level **metrics** (read pairs
merged, reads aligned, median depth, median mutation rate) under the same
names whatever tool counted the sample, so QC checks and comparisons do not
depend on the tool.

## Derived samples

A derived sample is a sample made from another one's reads before counting:

- **subsampled** reads (`kind: subsample`), to compare samples at equal depth;
- **single-hit filtered** reads (`kind: filter_singlehit`): ShapeMapper
  first finds the reads with at most one modification, and only those are
  counted.

Derived samples are defined at import and counted like any other sample;
their results trace back to the parent sample.

## Where ShapeMapper runs

ShapeMapper runs from a packaged container image, through Singularity on
Quest, so nobody installs it. In the Lucks Lab every run uses the lab's
shared copy on Quest: the official ShapeMapper 2 v2.3 release, unmodified,
whose results match the lab's native install file for file. Each run records
the image file and its checksum, the Singularity version and the exact
command, so a result says precisely which software made it.

A job counts the samples of one reaction group; several groups become
independent jobs that Quest runs in parallel. Slurm reporting success is not
enough: a job counts as done only after nerd has collected its output and
found every expected profile.

**Next:** [Count mutations](../howto/mut-count.md). **Reference:**
[mut_count](../cli/mut_count.md) (outputs and metrics),
[Settings files and executors](../cli/settings-files.md#shapemapper-in-a-container).
