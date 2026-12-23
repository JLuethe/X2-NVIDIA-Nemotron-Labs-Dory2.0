#!/usr/bin/env bash
# Install the tested binary archive into an isolated user directory.
set -euo pipefail
[[ $(uname -sm) == 'Linux aarch64' ]] || { echo 'Requires Linux ARM64'; exit 1; }
target=${1:-"$HOME/.local/opt/dory-x2-preview"}
if [[ -e $target || -L $target ]]; then echo "Destination already exists: $target" >&2; exit 1; fi
mkdir -p "$(dirname "$target")"
tmp=$(mktemp -d "$(dirname "$target")/.dory.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
archive=dory-x2-linux-arm64.tar.gz
curl --fail --location --retry 2 -o "$tmp/$archive" "https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0/releases/download/v0.6-preview/$archive"
(cd "$tmp" && echo "9e64b374754a73a76c4fe600c82987dcab52eae12808cb33da0ab4f79393efec  $archive" | sha256sum -c -)
tar -xzf "$tmp/$archive" -C "$tmp"
"$tmp/dory-x2/scripts/setup-preview.sh"
mv -T "$tmp/dory-x2" "$target"
printf 'Start chat with %q --x2-preview 4\n' "$target/dory"
