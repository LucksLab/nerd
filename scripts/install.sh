#!/bin/sh
# Install nerd, with uv: no Python, git or virtual environment to set up.
#
#   curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
#
# It installs uv (https://docs.astral.sh/uv/) if this computer has none, then
# `uv tool install` nerd from GitHub into its own environment, with its own
# Python 3.12 (downloaded by uv when missing), and puts `nerd` in ~/.local/bin.
# It asks nothing, so it also runs from a script or an AI agent. Run it again
# to repair an install; `nerd upgrade` moves to the newest release.
#
# Settings, as environment variables (they work through the pipe):
#   NERD_VERSION=v0.3.1     install that release (a tag or branch); default: the newest (main)
#   NERD_SOURCE=URL|PATH    install from another git URL or a local checkout
#   NERD_NO_MODIFY_PATH=1   leave the shell's startup files alone
set -eu

REPO="https://github.com/LucksLab/nerd"
PYTHON="3.12"
say() { printf 'nerd install: %s\n' "$*" >&2; }
die() { say "$*"; exit 1; }

find_uv() {
    for candidate in "${UV:-}" "$(command -v uv 2>/dev/null || true)" \
        "${UV_INSTALL_DIR:+$UV_INSTALL_DIR/uv}" "${XDG_BIN_HOME:+$XDG_BIN_HOME/uv}" \
        "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" /opt/homebrew/bin/uv /usr/local/bin/uv; do
        if [ -n "$candidate" ] && [ -x "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

uv_bin=$(find_uv || true)
if [ -z "$uv_bin" ]; then
    say "installing uv (Astral's Python installer) into ~/.local/bin"
    command -v curl >/dev/null 2>&1 || die "curl is missing; install uv by hand: https://docs.astral.sh/uv/"
    if [ -n "${NERD_NO_MODIFY_PATH:-}" ]; then
        curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
    else
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    uv_bin=$(find_uv) || die "uv was installed but cannot be found; open a new terminal and run this again"
fi
say "using $("$uv_bin" --version)"

source="${NERD_SOURCE:-$REPO}"
case "$source" in
    *://*) ;;
    *) [ -d "$source" ] || die "NERD_SOURCE=$source is not a URL or a folder"
       source="file://$(cd "$source" && pwd)" ;;
esac
requirement="nerd @ git+$source"
if [ -n "${NERD_VERSION:-}" ] && [ "$NERD_VERSION" != "latest" ]; then
    requirement="$requirement@$NERD_VERSION"
fi

say "installing $requirement"
# --force replaces a `nerd` command uv did not install (an old pip install) in uv's bin folder.
"$uv_bin" tool install --python "$PYTHON" --reinstall --force "$requirement"

bin_dir=$("$uv_bin" tool dir --bin)
if [ -z "${NERD_NO_MODIFY_PATH:-}" ]; then
    "$uv_bin" tool update-shell >/dev/null 2>&1 || true
fi
"$bin_dir/nerd" --version >/dev/null 2>&1 || die "nerd did not start from $bin_dir/nerd"

say "$("$bin_dir/nerd" --version) is installed at $bin_dir/nerd"
case ":$PATH:" in
    *":$bin_dir:"*) say "next: nerd ui (the web app opens and walks you through setup; nerd setup does it in the terminal)" ;;
    *) say "open a new terminal (or run: export PATH=\"$bin_dir:\$PATH\"), then: nerd ui (the web app opens and walks you through setup; nerd setup does it in the terminal)" ;;
esac
