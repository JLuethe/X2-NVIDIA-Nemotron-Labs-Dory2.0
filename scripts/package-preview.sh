#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=$PWD/.local/v06
mkdir -p "$out"
stage=$(mktemp -d "$out/stage.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
dest=$stage/dory-x2
mkdir -p "$dest"/{notices,.local/v04/rpc-prime/src/.libs}
cp --parents -a LICENSE chat dory kernels/{llama.cpp-LICENSE,hexagon-64x32.patch,msm-prime.patch,rpc-prime.patch,hmx-rect.patch,glu.patch,last-output.patch,prefill.patch,decode.patch} \
  scripts/{setup-preview.sh,x2.py,smoke.py,recover.py,phase1.py,prompts.json} \
  .local/build/bin/{llama-server,libllama-server-impl.so,lib*.so.1,lib*.so.1.*} \
  .local/rect/base/bin/libggml-base.so.1* \
  .local/rect-hmx-dma/{libggml-hexagon.so,dsp/libggml-htp-rect-v81.so} \
  .local/v05/{views/libllama.so.1,constants/k?.bin,constants/k?.json} "$dest/"
cp -a .local/v04/rpc-lib/libcdsprpc.so* "$dest/.local/v04/rpc-prime/src/.libs/"
ln -s rpc-prime/src/.libs "$dest/.local/v04/rpc-lib"
cp .local/v04/rpc-prime/LICENSE.txt "$dest/notices/FastRPC.txt"
cp .local/llama.cpp/vendor/cpp-httplib/LICENSE "$dest/notices/httplib.txt"
cp .local/llama.cpp/licenses/LICENSE-jsonhpp .local/LICENSE.OpenMDW-1.1 "$dest/notices/"
cp results/v06/PREVIEW.md "$dest/README.md"
# Remove absolute build directory search paths from staged ARM binaries.
for file in "$dest"/.local/{build/bin/*,v05/views/libllama.so.1,rect/base/bin/*,rect-hmx-dma/libggml-hexagon.so}; do
    [[ ! -L $file ]] || continue
    printf 'file(RPATH_REMOVE FILE "%s")\n' "$file" > "$stage/clean.cmake"
    cmake -P "$stage/clean.cmake"
done
(cd "$dest" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -C "$stage" --owner=0 --group=0 --sort=name --mtime=@0 -czf "$out/dory-x2-linux-arm64.tar.gz" dory-x2
(cd "$out" && sha256sum dory-x2-linux-arm64.tar.gz > dory-x2-linux-arm64.tar.gz.sha256)
