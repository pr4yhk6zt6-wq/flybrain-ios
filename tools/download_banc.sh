#!/usr/bin/env bash
# Fetch the public BANC v888 brain-and-nerve-cord data. No authentication.
# Data: CC BY 4.0 — BANC / FlyWire Consortium, Lee Lab (Harvard), Zetta.ai.
#
# The upstream files are overwritten IN PLACE (the Princeton edge list was
# re-exported in June 2026; the meta feather was rebuilt on 2026-12-28). An
# unpinned "banc-888" download once produced a green CI on data that no fresh
# download would ever produce again — the staleness was only caught when the
# cache expired on 2026-12-30. The hashes below pin the exact files every
# gate in this repository is measured against, so a re-export upstream can
# never silently change what this CI measures. If upstream legitimately
# re-exports:
#   1. fetch the new files by hand,  2. verify them against the BANC/FlyWire
#      release notes,  3. update the sums here,  4. bump the cache key in
#      .github/workflows/ios.yml (banc-888-v3),  5. re-measure the gates and
#      update docs/ASSUMPTIONS.md / docs/AUDIT.md / reports/item11_odor.md.
set -euo pipefail

DEST="${1:-data/banc}"
CODEX="https://storage.googleapis.com/flywire-data/codex/data/banc/888"
LEELAB="https://storage.googleapis.com/lee-lab_brain-and-nerve-cord-fly-connectome/compiled_data/banc_888"

SHA_neurons="40a2201554a8c34d2c4b07c8322543a07c1b3faf5acafbac363fd1a3d0fa617f"
SHA_connections="8772298eb69455759c7b4a23ee1d1843f5b389965e312524e652415f8a09b312"
SHA_feather="64305f0de88c28244c4bc291fad1501736fa4fef0c134369648647ed7d49534a"

mkdir -p "$DEST"

fetch() {
  local url="$1" name="$2" sha="$3"
  if [[ -s "$DEST/$name" ]]; then
    echo "  skip   $name (present)"
  else
    echo "  fetch  $name"
    curl -sS --retry 3 --fail -o "$DEST/$name" "$url/$name"
  fi
}

verify() {
  local name="$1" sha="$2"
  local got
  if command -v sha256sum >/dev/null 2>&1; then
    got=$(sha256sum "$DEST/$name" | cut -d' ' -f1)
  else
    got=$(shasum -a 256 "$DEST/$name" | cut -d' ' -f1)
  fi
  if [[ "$got" != "$sha" ]]; then
    echo "ERROR: $name failed the pinned hash check." >&2
    echo "       expected $sha" >&2
    echo "       got      $got" >&2
    echo "       Upstream may have re-exported BANC v888 again. This CI is pinned to the" >&2
    echo "       files every gate was measured on; see the header of this script before" >&2
    echo "       re-pinning. Do NOT just update the sum to make CI green." >&2
    exit 1
  fi
  echo "  pinned $name ok"
}

echo "Downloading BANC v888 -> $DEST  (~86 MB, hash-pinned)"

# NOTE: the BANC edge list is called connections_princeton.csv.gz, not
# connections.csv.gz as in the FAFB export.
fetch "$CODEX"  neurons.csv.gz              "$SHA_neurons"
fetch "$CODEX"  connections_princeton.csv.gz "$SHA_connections"
fetch "$LEELAB" banc_888_meta.feather        "$SHA_feather"

verify neurons.csv.gz              "$SHA_neurons"
verify connections_princeton.csv.gz "$SHA_connections"
verify banc_888_meta.feather        "$SHA_feather"

echo
ls -lh "$DEST"
echo "OK"
