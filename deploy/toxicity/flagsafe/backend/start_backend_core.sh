#!/usr/bin/env bash
set -Eeuo pipefail

# Debian's openssh-server package may generate host keys while the image is
# built.  Never reuse those baked-in keys across Jiuding jobs: replace them
# with keys unique to this container every time it starts.
mkdir -p /run/sshd /root/.ssh
chmod 700 /root/.ssh
rm -f /etc/ssh/ssh_host_*
ssh-keygen -A

# Fail immediately on an invalid sshd configuration.  Jiuding injects the
# user's authorized key when creating the pod; this image never embeds a key.
/usr/sbin/sshd -t
/usr/sbin/sshd -e

echo "[flagsafe] sshd is listening on port 22" >&2

if [[ "$#" -eq 0 ]]; then
  set -- python /app/server.py --host 0.0.0.0 --port 8000
fi

echo "[flagsafe] starting backend: $*" >&2
exec "$@"
