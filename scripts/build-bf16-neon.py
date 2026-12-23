"""Relink only the CPU library for an isolated BF16 reference on ARM64."""
from pathlib import Path
import shlex
import subprocess

root = Path(__file__).resolve().parents[1]
build = root/'.local/build/ggml/src'
cache = build/'CMakeFiles/ggml-cpu.dir'
src = root/'.local/llama.cpp/ggml/src/ggml-cpu/vec.cpp'
out = root/'.local/v07/neon'
out.mkdir(exist_ok=True,parents=True)
vec = out/'vec.cpp'
vec.write_bytes(src.read_bytes())
subprocess.run(['git','apply','--no-index',str(root/'kernels/bf16-neon.patch')],cwd=out,check=True)
flags = []
for line in (cache/'flags.make').read_text().splitlines():
    if line.startswith(('CXX_DEFINES =','CXX_INCLUDES =','CXX_FLAGS =')):
        flags.extend(shlex.split(line.split('=',1)[1]))
obj = out/'vec.o'
subprocess.run(['c++',*flags,'-I'+str(src.parent),'-c',str(vec),'-o',str(obj)],cwd=build,check=True)
link = [x for x in shlex.split((cache/'link.txt').read_text()) if not x.startswith('-Wl,--dependency-file=')]
link[link.index('CMakeFiles/ggml-cpu.dir/ggml-cpu/vec.cpp.o')] = str(obj)
link[link.index('-o')+1] = str(out/'libggml-cpu.so.1')
subprocess.run(link,cwd=build,check=True)
