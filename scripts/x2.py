"""Run matching X2 smoke prompts on CPU or Hexagon, using the same local GGUF."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess as sp
import time
import urllib.error

from smoke import SERVER, CASES, ROOT, THREADS, run_case, request, sha

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('device', choices=['cpu', 'htp'])
parser.add_argument('--loops', type=int, choices=range(1, 5), default=1)
parser.add_argument('--count', type=int, choices=range(1, 13), default=12)
parser.add_argument('--serve', type=int, metavar='PORT', help='Serve requests on loopback instead of testing')
parser.add_argument('--draft', action='store_true', help='Use the one-loop draft with a four-loop target')
parser.add_argument('--micro', action='store_true', help='One 4 + 2 token probe')
parser.add_argument('--quick', action='store_true', help='Short 32 + 8 benchmark with two measured repetitions')
parser.add_argument('--bench', action='store_true', help='Use fixed 128 prompt and 16 output tokens')
parser.add_argument('--low-memory', action='store_true',
                    help='Use partial HTP offload when FastRPC cannot allocate the full model')
parser.add_argument('--prompt-tokens', type=int, choices=[64, 128, 256, 512])
args = parser.parse_args()
if args.prompt_tokens is not None and (not args.bench or args.quick or args.micro):
    parser.error('--prompt-tokens requires --bench without --quick or --micro')
if args.quick or args.micro:
    args.bench = True
if args.low_memory and args.device != 'htp':
    parser.error('--low-memory requires htp')
model = Path(os.getenv('DORY_MODEL', '.local/dory-x2-loop-q8.gguf'))
cache = os.getenv('DORY_CACHE', 'per_loop')
if cache not in ('per_loop', 'last_loop'):
    parser.error('Unknown DORY_CACHE')
env = os.environ.copy()
if args.device == 'cpu':
    env.pop('GGML_BACKEND_PATH', None)
params = ['--device', 'none', '-ngl', '0']
htp = ROOT / '.local' / os.getenv('HTP_BUILD', 'hexagon')
rect = args.device == 'htp' and htp.name.startswith('rect')
dsp = htp / 'dsp' / ('libggml-htp-rect-v81.so' if rect else 'libggml-htp-v81.so')
if args.device == 'htp':
    if not os.access('/dev/fastrpc-cdsp', os.R_OK | os.W_OK):
        raise SystemExit('Current user needs read/write access to /dev/fastrpc-cdsp')
    local_rpc = ROOT / '.local/v04/rpc-lib'
    default_rpc = local_rpc if local_rpc.is_symlink() else '../X2-Nemotron-3.5-Decision/.local/fastrpc-x2/src/.libs'
    rpc = Path(env.get('FASTRPC_LIB', default_rpc)).resolve()
    if not (rpc / 'libcdsprpc.so').exists():
        raise SystemExit('Set FASTRPC_LIB to the X2 FastRPC library directory')
    env.update(GGML_BACKEND_PATH=str(htp / 'libggml-hexagon.so'),
               LD_LIBRARY_PATH=f"{htp}/dsp:{rpc}:{ROOT}/.local/build/bin",
               ADSP_LIBRARY_PATH=str(htp / 'dsp'), GGML_NO_BACKTRACE='1')
    if rect:
        base_lib = ROOT / '.local/rect/base/bin/libggml-base.so.1'
        if not all(p.is_file() for p in (dsp, base_lib, htp / 'libggml-hexagon.so')):
            raise SystemExit('Run scripts/build-rect.sh first')
        env['LD_LIBRARY_PATH'] = f"{base_lib.parent}:{env['LD_LIBRARY_PATH']}"
    params = ['--device', 'HTP0', '-ngl', '2' if args.low_memory else '999']
    if args.low_memory:
        # Keep the large vocabulary projection and host weights out of FastRPC.
        params.extend(['--no-host', '-ot', r'^output[.]weight$=CPU', '-ub', '16'])
        if os.environ.get('DORY_NO_OP_OFFLOAD') == '1':
            params.append('--no-op-offload')
graph = None
v07 = {"rect-pack4-dma", "rect-direct-dma", "rect-pipeline-dma", "rect-decay-dma", "rect-guard-dma"}
device_graphs = {"static", "dual", "phases", "fold"}
table_graphs = {"learned", "views", "resident"} | device_graphs

# A CPU retry must use the ordinary graph, even after a preview HTP failure.
graph_mode = os.environ.get("DORY_GRAPH", "0") if rect else "0"
if graph_mode not in ({"0", "1", "features", "decode-features", "glu"} | table_graphs):
    parser.error("Unknown DORY_GRAPH")
if graph_mode != "0":
    allowed = {"rect-glu-dma", "rect-square-dma", "rect-mv-dma", "rect-hmx-dma", "rect-meter-dma", "rect-meter-o3", "rect-meter-lto"} if graph_mode in ({"glu"} | table_graphs) else {"rect-last-dma"}
    if not rect or htp.name not in (allowed | v07 if graph_mode in ("views", "static") else allowed):
        parser.error("DORY_GRAPH requires the matching HTP build")
    graph = ROOT / ".local/v04" / ("graph" if graph_mode == "1" else graph_mode) / "libllama.so.1"
    if graph_mode in table_graphs:
        if args.draft or model.resolve() != (ROOT / ".local/v02/mixed/select.gguf").resolve():
            parser.error("The learned table requires the Select model with no draft")
        graph = ROOT / (".local/v07" if graph_mode in device_graphs else ".local/v06" if graph_mode == "resident" else ".local/v05") / graph_mode / "libllama.so.1"
        table = ROOT / (".local/v07/folded" if graph_mode == "fold" else ".local/v05/constants") / f"k{args.loops}.bin"
        meta = json.loads(table.with_suffix(".json").read_text())
        if meta != dict(model=sha(model), depth=args.loops, digest=sha(table)):
            parser.error("Conditioning table does not match the model and loop count")
        env["DORY_CONDITION_FILE"] = str(table)
    if graph_mode in device_graphs:
        if args.low_memory:
            parser.error("Device table requires full offload")
        params.extend(["--fit", "off"])
        if graph_mode in ("dual", "phases", "fold"):
            env["DORY_DUAL_GRAPH"] = "1"
    if not graph.is_file():
        parser.error("Build the isolated Dory graph first")
    env["LD_LIBRARY_PATH"] = f"{graph.parent}:{env['LD_LIBRARY_PATH']}"
    if str(graph) not in sp.check_output(["ldd", str(SERVER)], env=env, text=True):
        raise RuntimeError("Unexpected libllama path")
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = str(sock.getsockname()[1])
if args.serve is not None:
    if not 1 <= args.serve <= 65535 or args.bench:
        parser.error('Use a valid port and omit --bench with --serve')
    port = str(args.serve)
url = 'http://127.0.0.1:' + port
cmd = [str(SERVER), '-m', str(model), '--alias', 'dory', '--host', '127.0.0.1',
       '--port', port, '-lv', '5', '-t', THREADS, '-tb', THREADS, '-np', '1',
       '-c', '4096', '--jinja', '--reasoning', 'off', '--no-cache-prompt',
       '--cache-ram', '0', '--no-context-shift', '--override-kv',
       f'dory2.num_loops=int:{args.loops},dory2.recurrent_kv_cache_mode=str:{cache}', *params]
if args.draft:
    if args.loops not in (2, 4) or cache != 'per_loop':
        parser.error('Draft requires a native two- or four-loop per_loop target')
    if args.loops == 2 and model.resolve() != (ROOT / '.local/v04/verify2.gguf').resolve():
        parser.error('Prepare the two-loop verifier with scripts/draft.py --verifier')
    i = cmd.index('--override-kv')
    del cmd[i:i+2]
    cmd.extend(['--spec-type', 'draft-simple', '--spec-draft-model', '.local/v02/draft.gguf',
                '--spec-draft-n-max', '3', '--spec-draft-n-min', '1', '--spec-draft-ngl', '999' if args.device == 'htp' else '0',
                '--spec-draft-threads', THREADS, '--spec-draft-threads-batch', THREADS])
if not args.low_memory and os.getenv('DORY_UBATCH'):
    cmd.extend(['-ub', str(int(os.environ['DORY_UBATCH']))])
if args.serve is not None:
    if args.device == 'htp':
        probe = sp.run([str(SERVER), '--list-devices'], env=env, stdout=sp.PIPE,
                       stderr=sp.STDOUT, text=True, timeout=15)
        devices = probe.stdout
        if probe.returncode:
            raise SystemExit(devices[-2000:] + '\nHTP0 probe failed')
        if 'HTP0:' not in devices:
            raise SystemExit('HTP0 unavailable')
    cmd[cmd.index('-lv') + 1] = '5' if env.get('DORY_VERBOSE') == '1' else '3'
    if os.environ.get('DORY_API_KEY'):
        env['LLAMA_API_KEY'] = os.environ['DORY_API_KEY']
    os.execve(SERVER, cmd, env)
suffix = 'micro' if args.micro else 'quick' if args.quick else 'bench' if args.bench else str(args.count)
if args.prompt_tokens:
    suffix += f'-p{args.prompt_tokens}'
name = f'{args.device}-k{args.loops}-{suffix}'
if rect:
    name = htp.name + '-' + name
if graph:
    name += "-graph" if graph_mode == "1" else "-" + graph_mode
if args.draft:
    name += '-draft'
if args.low_memory:
    name += '-hybrid'
log = Path(os.getenv('DORY_LOG', f'.local/{name}.log'))
result = dict(model_sha256=meta["model"] if graph_mode in table_graphs else sha(model), device=args.device, loops=args.loops, command=cmd, cases=[])
if args.device == 'htp':
    if args.low_memory:
        result['offload'] = 'hybrid'
    result.update(host=sha(htp / 'libggml-hexagon.so'), dsp=sha(dsp),
                  fastrpc=sha(rpc / 'libcdsprpc.so'))
if graph:
    result['graph_lib'] = sha(graph)
    if graph_mode in table_graphs:
        result['conditioning'] = meta['digest']
if rect:
    result.update(ggml_base=sha(base_lib), patch=sha(Path('kernels/hexagon-64x32.patch')))
    if htp.name.startswith('rect-meter-') or htp.name.endswith('-dma') or htp.name in ('rect-decode', 'rect-overlap', 'rect-prefill'):
        result.update(htp_build=htp.name, allocator_patch=sha(Path('kernels/msm-prime.patch')))
    if htp.name in v07:
        if htp.name == "rect-pipeline-dma":
            result["pack4_patch"] = sha(Path("kernels/pack4.patch"))
        variant = htp.name.split("-")[1]
        result["experiment_patch"] = sha(Path("kernels") / (("quarantine" if variant == "guard" else variant)+".patch"))
    if htp.name == "rect-square-dma":
        result.update(square_patch=sha(Path("kernels/square.patch")))
    if htp.name == 'rect-mv-dma':
        result.update(mv_patch=sha(Path('kernels/mv.patch')))
    if htp.name in v07 or htp.name in ('rect-square-dma', 'rect-mv-dma', 'rect-hmx-dma', 'rect-meter-dma', 'rect-meter-o3', 'rect-meter-lto'):
        result.update(hmx_patch=sha(Path('kernels/hmx-rect.patch')),
                      gdn_select=env.get("GGML_HEXAGON_GDN_SELECT", "2"))
    if htp.name in v07 or htp.name in ('rect-glu-dma', 'rect-square-dma', 'rect-mv-dma', 'rect-hmx-dma', 'rect-meter-dma', 'rect-meter-o3', 'rect-meter-lto'):
        result.update(glu_patch=sha(Path('kernels/glu.patch')))
    if htp.name in v07 or htp.name in ('rect-last-dma', 'rect-glu-dma', 'rect-square-dma', 'rect-mv-dma', 'rect-hmx-dma', 'rect-meter-dma', 'rect-meter-o3', 'rect-meter-lto'):
        result.update(last_patch=sha(Path('kernels/last-output.patch')))
    if htp.name in v07 or htp.name in ('rect-prefill', 'rect-last-dma', 'rect-glu-dma', 'rect-square-dma', 'rect-mv-dma', 'rect-hmx-dma', 'rect-meter-dma', 'rect-meter-o3', 'rect-meter-lto'):
        result.update(prefill_patch=sha(Path('kernels/prefill.patch')))
    if htp.name in v07 or htp.name in ('rect-decode', 'rect-prefill', 'rect-last-dma', 'rect-glu-dma', 'rect-square-dma', 'rect-mv-dma', 'rect-hmx-dma', 'rect-meter-dma', 'rect-meter-o3', 'rect-meter-lto'):
        result.update(decode_patch=sha(Path('kernels/decode.patch')))
with log.open('w') as f:
    proc = sp.Popen(cmd, env=env, stdout=f, stderr=sp.STDOUT)
    try:
        deadline = time.monotonic() + 120
        while True:
            if proc.poll() is not None or time.monotonic() > deadline:
                logs = log.read_text(errors='replace')
                if args.device == 'htp' and not args.low_memory and 'rpcmem_alloc failed' in logs:
                    raise RuntimeError(f'FastRPC allocation failed. Try --low-memory for partial '
                                       f'HTP offload. See {log}')
                raise RuntimeError(logs[-1400:])
            try:
                if request(url + '/health')['status'] == 'ok':
                    break
            except urllib.error.URLError:
                pass
            time.sleep(.25)
        logs = log.read_text(errors='replace')
        if not re.search(rf'n_layer\s+= {28 + 24 * args.loops}\b', logs):
            raise RuntimeError('Unexpected layer count')
        if args.draft and not re.search(r'n_layer\s+= 52\b', logs):
            raise RuntimeError('Missing one-loop draft model')
        if args.device == 'htp':
            placements = [s for s in logs.splitlines() if 'HTP0' in s and 'model buffer size' in s]
            if not any(float(m) > 0 for line in placements for m in re.findall(
                    r'HTP0 model buffer size =\s*([0-9.]+) MiB', line)):
                raise RuntimeError(f'No HTP0 model placement. Inspect {log}')
            result['placement'] = placements
        if args.bench:
            n_in, n_out, trials = (32, 8, 3) if args.quick else (128, 16, 4)
            if args.micro:
                n_in, n_out, trials = 4, 2, 1
            if args.prompt_tokens:
                n_in = args.prompt_tokens
            text = ('The weather station records hourly temperature and wind speed. ' * 64)
            tokens = request(url + '/tokenize', {'content': text, 'add_special': True})['tokens'][:n_in]
            result['input'] = tokens
            for i in range(trials):
                start = time.perf_counter()
                reply = request(url + '/completion', {
                    'prompt': tokens, 'n_predict': n_out, 'temperature': 0, 'seed': 42,
                    'ignore_eos': True, 'return_tokens': True, 'cache_prompt': False,
                })
                t = reply['timings']
                if t['prompt_n'] != n_in or t['predicted_n'] != n_out or t.get('cache_n', 0):
                    raise ValueError(t)
                row = dict(wall_ms=(time.perf_counter()-start)*1000, warmup=i == 0 and not args.micro, timings=t, tokens=reply['tokens'])
                result['cases'].append(row)
                print(name, i, t['prompt_per_second'], t['predicted_per_second'], flush=True)
        for case in ([] if args.bench else CASES[:args.count]):
            row = run_case(url, case)
            result['cases'].append(row)
            print(name, row['id'], repr(row['answer']), row['correct'], row['seconds'], flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()
result['exit_code'] = proc.returncode
out = Path(os.getenv('DORY_RESULTS', '.local/results/x2'))
out.mkdir(exist_ok=True, parents=True)
(out / f'{name}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
