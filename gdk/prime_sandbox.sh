#!/bin/sh
# Invoked only by prime_guard after unshare creates private mount, network, user and PID namespaces.
set -eu
[ "$$" -eq 1 ] && [ "$(id -u)" -eq 0 ] || exit 71
root=$1
runtime=$2
kernel=$3
bridge=$4
ip link set lo up
[ "$(ip -o link show | wc -l)" -eq 1 ] || exit 72
mount -t tmpfs -o size=768m,nosuid,nodev tmpfs "$root"
cd "$root"
mkdir -p usr/bin usr/lib usr/share/zoneinfo proc dev etc tmp relay agent kernel home/agent run
for p in usr/bin usr/lib/x86_64-linux-gnu usr/lib/python3.12 usr/share/zoneinfo; do
    mkdir -p "$p"
    mount --bind "/$p" "$p"
    mount -o remount,bind,ro,nosuid,nodev "$p"
done
for p in bin lib; do ln -s "usr/$p" "$p"; done
if [ -d /usr/lib64 ]; then
    mkdir usr/lib64
    mount --bind /usr/lib64 usr/lib64
    mount -o remount,bind,ro,nosuid,nodev usr/lib64
    ln -s usr/lib64 lib64
fi
for p in null zero random urandom; do touch "dev/$p"; mount --bind "/dev/$p" "dev/$p"; done
mount -t proc -o nosuid,nodev,noexec proc proc
ln -s /proc/self/fd dev/fd
printf 'agent:x:0:0:agent:/home:/bin/sh\n' > etc/passwd
printf 'agent:x:0:\n' > etc/group
printf '127.0.0.1 localhost\n' > etc/hosts
cp /etc/protocols etc/
mount --bind "$runtime" agent
mount --bind "$kernel" kernel
mount --bind "$bridge" relay
for p in agent kernel relay; do mount -o remount,bind,ro,nosuid,nodev "$p"; done
cp relay/models.json home/agent/
ulimit -c 0
ulimit -n 256
ulimit -t 150
exec chroot . /usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all \
    /usr/bin/env -i PATH=/usr/bin:/bin HOME=/home TMPDIR=/tmp LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 \
    PI_OFFLINE=1 PI_SKIP_VERSION_CHECK=1 PRIME_AGENT_TELEMETRY=0 PRIME_AGENT_CODING_AGENT_DIR=/home/agent \
    PRIME_AGENT_KERNEL_PYTHON=/kernel/bin/python OPENBLAS_NUM_THREADS=1 /bin/sh -ec '
    cd /run
    test ! -e /mnt/c
    test ! -e /home/.prime
    grep -Eq "^CapEff:[[:space:]]+0+$" /proc/self/status
    socat TCP4-LISTEN:17842,bind=127.0.0.1,reuseaddr,fork UNIX-CONNECT:/relay/socket &
    exec /agent/prime-agent --mode json --no-context-files --no-skills --no-prompt-templates \
        --provider prime-inference --model PrimeIntellect/INTELLECT-4-free --thinking low --no-session -p "$(cat /relay/task)"
'
