#!/usr/bin/env bash
# Run inside the extracted X2 preview archive.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -sm) == 'Linux aarch64' ]] || { echo 'Requires ARM64 Linux'; exit 1; }
sha256sum --quiet -c SHA256SUMS
dest=.local/v02/mixed/select.gguf
mkdir -p "$(dirname "$dest")"
hash=7f5f6ccdbeae3c09c3576bba0ef7c856b23b898fdd89747802bc6dee30367aa3
check_file() { echo "$hash  $1" | sha256sum -c -; }
if [[ -f $dest ]]; then
    check_file "$dest"
else
    file=$(mktemp "$dest.XXXXXXXX")
    trap 'rm -f "$file"' EXIT
    if [[ -n ${DORY_SOURCE_GGUF:-} ]]; then
        cp --reflink=auto "$DORY_SOURCE_GGUF" "$file"
    else
        curl -fL --retry 2 -o "$file" https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/a63d8beec44a9e90eb8d16df4b23b5f68cc1f858/Dory2.0-4B-X2-Select-Q5-Q6-v0.2.gguf
    fi
    check_file "$file"
    mv "$file" "$dest"
fi
echo 'Start with ./dory --x2-preview 4 or ./dory --mixed 4 --cpu'
