#!/usr/bin/env bash
# Optional legacy overlay only. Set JIUDING_TARGET to an authorized SSH destination.
# Stream only the two source files, and never change an existing deployment.
set -euo pipefail
cd "$(dirname "$0")"
target=${JIUDING_TARGET:?Set JIUDING_TARGET to the authorized Jiuding SSH destination}
opts=(-T -o ConnectTimeout=15 -p "${JIUDING_PORT:-2222}")
if [[ -n "${JIUDING_KEY:-}" ]]; then opts+=(-o IdentitiesOnly=yes -i "$JIUDING_KEY"); fi
dest=/share/project/shared/models/flagsafe/toxity/deploy/three-jobs-v1.1.3
manifest=$(sha256sum server.py; cd reward_model_two_dev && sha256sum llama_prefill.py)
tar -cf - server.py -C reward_model_two_dev llama_prefill.py | ssh "${opts[@]}" "$target" "bash -ec '
  set -uo pipefail
  test -d $(dirname "$(dirname "$dest")")/base_models || exit 1
  test ! -L $(dirname "$dest") || exit 1
  test -d $(dirname "$dest") || mkdir -m 755 $(dirname "$dest")
  if [[ ! -e $dest && ! -L $dest ]]; then
    mkdir -m 755 $dest
    tar --no-same-owner -xf - -C $dest
    chmod 644 $dest/server.py $dest/llama_prefill.py
  else
    cat >/dev/null
    test -d $dest && test ! -L $dest || exit 1
  fi
  cd $dest
  echo \"$manifest\" | sha256sum -c -
'"
