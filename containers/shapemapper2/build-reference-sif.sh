#!/usr/bin/env bash
# Build a SIF of the official ShapeMapper2 v2.3 release, the same contents as
# Dockerfile.reference, on a cluster without root, Docker or fakeroot.
#
#   module load singularityce/4.3.1-gcc-8.5.0      # or apptainer
#   containers/shapemapper2/build-reference-sif.sh OUTPUT.sif [WORK_DIR]
#
# Steps: pull the pinned Debian base as a sandbox, unpack the checksum-pinned
# release archive into /opt/shapemapper2, add the license records and the
# environment Dockerfile.reference sets, and pack the sandbox into OUTPUT.sif
# (read-only). No step runs code inside the image, so no privileges are needed.
#
# This image carries the release's own Bowtie2 2.3.4.3, BBMerge 37.78 and
# Miniconda environment, so its results match a native install of the
# release. It is for use inside the lab: see COMPLIANCE.md before sharing it.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${1:-}"
if [[ -z "${out}" || "${out}" != *.sif ]]; then
  echo "usage: $0 OUTPUT.sif [WORK_DIR]" >&2
  exit 2
fi
out="$(cd "$(dirname "${out}")" && pwd)/$(basename "${out}")"
work="${2:-$(dirname "${out}")/.build-reference.$$}"

if command -v apptainer >/dev/null 2>&1; then
  runtime=apptainer
elif command -v singularity >/dev/null 2>&1; then
  runtime=singularity
else
  echo "Apptainer or Singularity is required (module load ...)" >&2
  exit 2
fi

base="debian:bookworm-slim@sha256:362e64223cc0da95422b3b13c045186fc0a81250e765d31c025fbddf257f6143"
release_url="https://github.com/Weeks-UNC/shapemapper2/releases/download/v2.3/shapemapper2-2.3.tar.gz"
release_sha256="c3f14fdd782266522b377b1c22986b98cf9949164ec3f4d582fbe65da5e53ec6"

mkdir -p "${work}/tmp" "${work}/cache"
cleanup() { chmod -R u+w "${work}" 2>/dev/null || true; rm -rf "${work}"; }
trap cleanup EXIT
export APPTAINER_TMPDIR="${work}/tmp" SINGULARITY_TMPDIR="${work}/tmp"
export APPTAINER_CACHEDIR="${work}/cache" SINGULARITY_CACHEDIR="${work}/cache"

archive="${work}/shapemapper2-2.3.tar.gz"
echo "==> downloading the ShapeMapper2 v2.3 release archive"
curl -fsSL --retry 3 -o "${archive}" "${release_url}"
echo "${release_sha256}  ${archive}" | sha256sum -c -

echo "==> pulling the Debian base"
root="${work}/root"
"${runtime}" build --sandbox "${root}" "docker://${base}"

echo "==> unpacking the release into /opt/shapemapper2"
tar -xzf "${archive}" -C "${root}/opt"
mv "${root}/opt/shapemapper2-2.3" "${root}/opt/shapemapper2"
rm -rf "${root}/opt/shapemapper2/.git" "${archive}"

licenses="${root}/usr/share/licenses/nerd-shapemapper2"
mkdir -p "${licenses}"
cp -R "${here}/LICENSES" "${licenses}/"
cp "${here}/THIRD_PARTY_NOTICES.md" "${here}/source-manifest.tsv" \
   "${here}/conda-packages.tsv" "${here}/copyleft-conda-packages.tsv" "${licenses}/"

# Dockerfile.reference's ENV, ENTRYPOINT and labels.
cat > "${root}/.singularity.d/env/90-environment.sh" <<'EOF'
#!/bin/sh
export SHAPEMAPPER_ROOT_DIR=/opt/shapemapper2
export PATH=/opt/shapemapper2:/opt/shapemapper2/internals/bin:/opt/shapemapper2/internals/thirdparty/miniconda/envs/shapemapper_make/bin:/opt/shapemapper2/internals/thirdparty/bowtie2:/opt/shapemapper2/internals/thirdparty/pipeviewer/bin:/opt/shapemapper2/internals/thirdparty/ghostscript:$PATH
EOF
cat > "${root}/.singularity.d/runscript" <<'EOF'
#!/bin/sh
exec /opt/shapemapper2/shapemapper "$@"
EOF
chmod 0755 "${root}/.singularity.d/env/90-environment.sh" "${root}/.singularity.d/runscript"
cat > "${root}/.singularity.d/labels.json" <<EOF
{
  "org.opencontainers.image.title": "NERD ShapeMapper2 reference",
  "org.opencontainers.image.description": "The official ShapeMapper2 v2.3 release archive, unmodified",
  "org.opencontainers.image.version": "2.3-reference",
  "org.opencontainers.image.vendor": "Lucks Lab",
  "io.nerd.shapemapper.upstream": "https://github.com/Weeks-UNC/shapemapper2/releases/tag/v2.3",
  "io.nerd.shapemapper.archive-sha256": "${release_sha256}",
  "io.nerd.shapemapper.base": "${base}",
  "io.nerd.shapemapper.distribution": "lab-internal"
}
EOF

echo "==> packing ${out}"
"${runtime}" build --force "${out}.tmp" "${root}"
chmod 0444 "${out}.tmp"
mv -f "${out}.tmp" "${out}"
"${runtime}" exec --cleanenv "${out}" shapemapper --version
sha256sum "${out}"
