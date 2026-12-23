"""Build an isolated Dory graph experiment with the existing CMake unity cache."""
import shlex
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
build = root / ".local/build/src"
cache = build / "CMakeFiles/llama.dir"
src = root / ".local/llama.cpp/src/models/dory2.cpp"
out = root / ".local/v04/graph"
dest = out / "src/models/dory2.cpp"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_bytes(src.read_bytes())
for patch in ["condition", "last-output-model"]:
    subprocess.run(["git", "apply", "--no-index", str(root / "kernels" / (patch + ".patch"))],
                   cwd=out, check=True)
unit, = (p for p in (cache / "Unity").glob("*.cxx") if str(src) in p.read_text())
override = out / "dory.cxx"
override.write_text(unit.read_text().replace(str(src), str(dest)))
flags = []
for line in (cache / "flags.make").read_text().splitlines():
    if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS =")):
        flags.extend(shlex.split(line.split("=", 1)[1]))
obj = out / "dory.o"
subprocess.run(["c++", *flags, "-I"+str(src.parent), "-c", str(override), "-o", str(obj)],
               cwd=build, check=True)
link = [x for x in shlex.split((cache / "link.txt").read_text()) if not x.startswith("-Wl,--dependency-file=")]
link[link.index(str(unit.relative_to(build))+".o")] = str(obj)
link[link.index("-o")+1] = str(out / "libllama.so.1")
subprocess.run(link, cwd=build, check=True)
