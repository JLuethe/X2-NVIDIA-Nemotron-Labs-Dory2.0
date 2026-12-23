"""Link the separate prefill/decode schedulers with the static-table objects."""
from pathlib import Path
import argparse
import shlex
import subprocess

root = Path(__file__).resolve().parents[1]
build = root/'.local/build/src'
cache = build/'CMakeFiles/llama.dir'
src = root/'.local/llama.cpp/src/llama-context.cpp'
parser = argparse.ArgumentParser()
parser.add_argument("--phases", action="store_true")
variant = "phases" if parser.parse_args().phases else "dual"
out = root/".local/v07"/variant
context = out/'src/llama-context.cpp'
context.parent.mkdir(exist_ok=True,parents=True)
context.write_bytes(src.read_bytes())
subprocess.run(['git','apply','--no-index',str(root/"kernels"/(variant+".patch"))],cwd=out,check=True)
flags = []
for line in (cache/'flags.make').read_text().splitlines():
    if line.startswith(('CXX_DEFINES =','CXX_INCLUDES =','CXX_FLAGS =')):
        flags.extend(shlex.split(line.split('=',1)[1]))
obj = out/'context.o'
subprocess.run(['c++',*flags,'-I'+str(src.parent),'-c',str(context),'-o',str(obj)],cwd=build,check=True)
link = [x for x in shlex.split((cache/'link.txt').read_text()) if not x.startswith('-Wl,--dependency-file=')]
unit, = (p for p in (cache/'Unity').glob('*.cxx') if str(src.parent/'models/dory2.cpp') in p.read_text())
link[link.index(str(unit.relative_to(build))+'.o')] = str(out.parent/'static/dory.o')
link[link.index('CMakeFiles/llama.dir/llama-model.cpp.o')] = str(out.parent/'static/model.o')
link[link.index('CMakeFiles/llama.dir/llama-context.cpp.o')] = str(obj)
link[link.index('-o')+1] = str(out/'libllama.so.1')
subprocess.run(link,cwd=build,check=True)
