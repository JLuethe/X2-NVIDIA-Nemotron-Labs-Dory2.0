#!/usr/bin/env bash
# Local deployment bundle for a matching Linux X2 system. No weights or SDK headers.
set -euo pipefail
cd "$(dirname "$0")/.."
archive=.local/v03/runtime-linux-arm64.tar.gz
mkdir -p .local/v03
tar -czf "$archive.tmp" README.md LICENSE HEXAGON.md kernels/{llama.cpp-LICENSE,hexagon-64x32.patch,msm-prime.patch} \
    chat dory install.sh scripts/{x2,phase1,recover,route,adaptive,cool-run,smoke}.py scripts/prompts.json \
    .local/build/bin/{llama-server,libllama-server-impl.so,lib*.so.1,lib*.so.1.*} \
    .local/rect/base/bin/libggml-base.so.1* .local/rect-eight-dma/{libggml-hexagon.so,dsp/libggml-htp-rect-v81.so}
mv "$archive.tmp" "$archive"
sha256sum "$archive"
