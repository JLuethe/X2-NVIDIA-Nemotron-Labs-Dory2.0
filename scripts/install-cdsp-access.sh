#!/usr/bin/env bash
# Give the invoking account access to the non-secure CDSP device only.
set -euo pipefail
account=${SUDO_USER:-$(id -un)}
if [[ $(id -u) == 0 && -n ${PKEXEC_UID:-} ]]; then account=$(id -nu "$PKEXEC_UID"); fi
[[ $account =~ ^[a-z_][a-z0-9_-]*$ && $account != root ]] || exit 2
rule=/etc/udev/rules.d/70-dory-cdsp.rules
contents="ACTION==\"add|change\", SUBSYSTEM==\"misc\", KERNEL==\"fastrpc-cdsp\", RUN+=\"/usr/bin/setfacl -m u:$account:rw /dev/fastrpc-cdsp\""
if [[ ${1:-} == --print ]]; then echo "$contents"; exit; fi
if (( EUID != 0 )); then exec sudo -- "$0"; fi
if [[ -L $rule || ( -e $rule && $(cat "$rule") != "$contents" ) ]]; then
    echo "Refusing to replace a different rule at $rule" >&2
    exit 1
fi
tmp=$(mktemp --suffix=.rules)
trap 'rm -f "$tmp"' EXIT
echo "$contents" >"$tmp"
udevadm verify "$tmp"
install -o root -g root -m 0644 "$tmp" "$rule"
udevadm control --reload-rules
udevadm trigger --action=change --settle /sys/class/misc/fastrpc-cdsp
getfacl -cp /dev/fastrpc-cdsp | grep -Fx "user:$account:rw-"
