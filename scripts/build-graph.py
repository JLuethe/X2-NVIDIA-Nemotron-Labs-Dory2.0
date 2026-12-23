"""Build an isolated Dory graph experiment with the existing CMake unity cache."""
import argparse
import shlex
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
build = root / ".local/build/src"
cache = build / "CMakeFiles/llama.dir"
src = root / ".local/llama.cpp/src/models/dory2.cpp"
parser = argparse.ArgumentParser()
parser.add_argument("--features", action="store_true")
parser.add_argument("--decode-features", action="store_true")
parser.add_argument("--glu", action="store_true")
parser.add_argument("--learned", action="store_true")
parser.add_argument("--views", action="store_true")
parser.add_argument("--resident", action="store_true")
parser.add_argument("--static", action="store_true")
parser.add_argument("--fold", action="store_true")
args = parser.parse_args()
if args.fold:
    args.static = True
if args.static:
    if args.resident: parser.error("Choose one table lifetime")
    args.views = True
if args.resident:
    args.views = True
if args.views:
    args.learned = True
if args.learned:
    args.glu = True
if args.glu:
    args.decode_features = True
if args.decode_features:
    args.features = True
out = root / ".local/v04" / ("features" if args.features else "graph")
if args.decode_features:
    out = root / ".local/v04/decode-features"
if args.glu:
    out = root / ".local/v04/glu"
if args.learned:
    out = root / ".local/v05/learned"
if args.views:
    out = root / ".local/v05/views"
if args.resident:
    out = root / ".local/v06/resident"
if args.static:
    out = root / ".local/v07/static"
if args.fold:
    out = root / ".local/v07/fold"
dest = out / "src/models/dory2.cpp"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_bytes(src.read_bytes())
patches = ["condition", "last-output-model"]
if args.features:
    patches.append("features")
if args.decode_features:
    patches.append("decode-features")
if args.glu:
    patches.append("glu-model")
if args.learned:
    patches.append("learned")
if args.views:
    patches.append("views")
if args.resident:
    patches.append("resident")
if args.static:
    (out/"src/llama-model.cpp").write_bytes((src.parents[1]/"llama-model.cpp").read_bytes())
    patches.append("static")
if args.fold:
    patches.append("fold")
for patch in patches:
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
if args.fold:
    link[link.index("CMakeFiles/llama.dir/llama-model.cpp.o")] = str(out.parent/"static/model.o")
    link[link.index("CMakeFiles/llama.dir/llama-context.cpp.o")] = str(out.parent/"phases/context.o")
elif args.static:
    model_obj = out / "model.o"
    subprocess.run(["c++", *flags, "-I"+str(src.parents[1]), "-c", str(out/"src/llama-model.cpp"), "-o", str(model_obj)],
                   cwd=build, check=True)
    link[link.index("CMakeFiles/llama.dir/llama-model.cpp.o")] = str(model_obj)
link[link.index("-o")+1] = str(out / "libllama.so.1")
subprocess.run(link, cwd=build, check=True)
