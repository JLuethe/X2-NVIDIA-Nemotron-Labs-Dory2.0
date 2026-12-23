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
parser.add_argument('--bench', action='store_true', help='Use fixed 128 prompt and 16 output tokens')
parser.add_argument('--low-memory', action='store_true',
                    help='Use partial HTP offload when FastRPC cannot allocate the full model')
args = parser.parse_args()
if args.low_memory and args.device != 'htp':
    parser.error('--low-memory requires htp')
model = Path(os.getenv('DORY_MODEL', '.local/dory-x2-loop-q8.gguf'))
cache = os.getenv('DORY_CACHE', 'per_loop')
if cache not in ('per_loop', 'last_loop'):
    parser.error('Unknown DORY_CACHE')
env = os.environ.copy()
params = ['--device', 'none', '-ngl', '0']
htp = ROOT / '.local' / os.getenv('HTP_BUILD', 'hexagon')
rect = args.device == 'htp' and htp.name.startswith('rect')
dsp = htp / 'dsp' / ('libggml-htp-rect-v81.so' if rect else 'libggml-htp-v81.so')
if args.device == 'htp':
    if not os.access('/dev/fastrpc-cdsp', os.R_OK | os.W_OK):
        raise SystemExit('Current user needs read/write access to /dev/fastrpc-cdsp')
    rpc = Path(env.get('FASTRPC_LIB', '../X2-Nemotron-3.5-Decision/.local/fastrpc-x2/src/.libs')).resolve()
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
if not args.low_memory and os.getenv('DORY_UBATCH'):
    cmd.extend(['-ub', str(int(os.environ['DORY_UBATCH']))])
if args.serve is not None:
    if args.device == 'htp':
        devices = sp.check_output([str(SERVER), '--list-devices'], env=env, stderr=sp.STDOUT, text=True)
        if 'HTP0:' not in devices:
            raise SystemExit('HTP0 unavailable')
    cmd[cmd.index('-lv') + 1] = '3'
    if os.environ.get('DORY_API_KEY'):
        env['LLAMA_API_KEY'] = os.environ['DORY_API_KEY']
    os.execve(SERVER, cmd, env)
suffix = 'bench' if args.bench else str(args.count)
name = f'{args.device}-k{args.loops}-{suffix}'
if rect:
    name = htp.name + '-' + name
if args.low_memory:
    name += '-hybrid'
log = Path(os.getenv('DORY_LOG', f'.local/{name}.log'))
result = dict(model_sha256=sha(model), device=args.device, loops=args.loops, command=cmd, cases=[])
if args.device == 'htp':
    if args.low_memory:
        result['offload'] = 'hybrid'
    result.update(host=sha(htp / 'libggml-hexagon.so'), dsp=sha(dsp),
                  fastrpc=sha(rpc / 'libcdsprpc.so'))
if rect:
    result.update(ggml_base=sha(base_lib), patch=sha(Path('kernels/hexagon-64x32.patch')))
    if htp.name.endswith('-dma'):
        result.update(htp_build=htp.name, allocator_patch=sha(Path('kernels/msm-prime.patch')))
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
        if args.device == 'htp':
            placements = [s for s in logs.splitlines() if 'HTP0' in s and 'model buffer size' in s]
            if not any(float(m) > 0 for line in placements for m in re.findall(
                    r'HTP0 model buffer size =\s*([0-9.]+) MiB', line)):
                raise RuntimeError(f'No HTP0 model placement. Inspect {log}')
            result['placement'] = placements
        if args.bench:
            text = ('The weather station records hourly temperature and wind speed. ' * 20)
            tokens = request(url + '/tokenize', {'content': text, 'add_special': True})['tokens'][:128]
            result['input'] = tokens
            for i in range(4):
                reply = request(url + '/completion', {
                    'prompt': tokens, 'n_predict': 16, 'temperature': 0, 'seed': 42,
                    'ignore_eos': True, 'return_tokens': True, 'cache_prompt': False,
                })
                t = reply['timings']
                if t['prompt_n'] != 128 or t['predicted_n'] != 16 or t.get('cache_n', 0):
                    raise ValueError(t)
                row = dict(warmup=i == 0, timings=t, tokens=reply['tokens'])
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
