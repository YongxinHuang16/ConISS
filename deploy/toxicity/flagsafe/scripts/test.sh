#!/usr/bin/env bash
# Local-only checks. No external jrun, FRP or GPU request.
set -euo pipefail
cd "$(dirname "$0")/.."
for script in scripts/*.sh frontend/*.sh backend/start*.sh backend/stage-three.sh lifecycle/*.sh; do
  bash -n "$script"
done
sh -n frontend/start_frontend.sh
node frontend/test_fleet.js
node lifecycle/test_frontend.js
python3 -B -m unittest discover -s lifecycle -p 'test_*.py'
if [[ $# -gt 0 ]]; then
  # Run the backend tests against the image's installed application, with no models or network.
  tar -C backend -cf - test_chat.py test_dual.py test_pinned.py test_stage_cache.py |
    docker run --rm -i --pull=never --network none --read-only --user 65534:65534 \
      --cap-drop=ALL --security-opt no-new-privileges --tmpfs /tmp:rw,noexec,nosuid,size=192m \
      -e HOME=/tmp -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= --entrypoint /bin/sh "$1" -ec '
        mkdir /tmp/check
        cd /tmp/check
        tar -xf -
        export PYTHONPATH=/tmp/check:/app
        python -B -m unittest -q test_chat test_dual test_pinned test_stage_cache
      '
fi
