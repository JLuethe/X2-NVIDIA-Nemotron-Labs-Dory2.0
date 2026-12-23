"""Run the Dory BF16 CPU smoke suite from the repository root."""
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import subprocess as sp
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
MODEL = Path('.local/dory-bf16.gguf')
SERVER = Path('.local/build/bin/llama-server')
OUT = Path('results/bf16')
PROMPTS = Path('scripts/prompts.json')
CASES = json.loads(PROMPTS.read_text())
THREADS = os.getenv('THREADS', '12')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def capture(*args):
    return sp.check_output(args, text=True).strip()


def request(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data, {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        if e.code != 503:
            raise RuntimeError(e.read().decode()) from e
        raise


def match(answer, expected):
    if expected.startswith(('[', '{')):
        try:
            return json.dumps(json.loads(answer), separators=(',', ':')) == expected
        except ValueError:
            return False
    return answer.strip() == expected


def run_case(url, case):
    name, prompt, expected = case
    start = time.monotonic()
    data = request(url + '/v1/chat/completions', {
        'model': 'dory', 'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0, 'seed': 42, 'max_tokens': 32, 'cache_prompt': False,
        'chat_template_kwargs': {'enable_thinking': False}, 'logprobs': True, 'top_logprobs': 3,
    })
    elapsed = time.monotonic() - start
    c = data['choices'][0]
    answer = c['message']['content'] or ''
    probs = c['logprobs']['content']
    scores = [p['logprob'] for token in probs for p in token['top_logprobs']]
    if not scores or not all(map(math.isfinite, scores)):
        raise ValueError(f'Invalid log probabilities on {name}')
    return dict(id=name, answer=answer, finish=c['finish_reason'],
                correct=c['finish_reason'] == 'stop' and match(answer, expected),
                seconds=round(elapsed, 4), usage=data['usage'], timings=data.get('timings'),
                finite_top_logprobs=len(scores))


def suite(k):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = str(sock.getsockname()[1])
    url = 'http://127.0.0.1:' + port
    args = [str(SERVER), '-m', str(MODEL), '--alias', 'dory', '--host', '127.0.0.1',
            '--port', port, '-lv', '5', '-t', THREADS, '-tb', THREADS,
            '-c', '4096', '-np', '1', '--jinja', '--reasoning', 'off',
            '--no-cache-prompt', '--cache-ram', '0', '--no-context-shift', '--override-kv',
            f'dory2.num_loops=int:{k},dory2.recurrent_kv_cache_mode=str:per_loop']
    log = Path(f'.local/server-{k}.log')
    print('Starting', k, flush=True)
    start = time.monotonic()
    with log.open('w') as f:
        proc = sp.Popen(args, stdout=f, stderr=sp.STDOUT,
                        env=dict(os.environ, LD_PRELOAD=str(ROOT / '.local/trace.so')))
        try:
            while True:
                if proc.poll() is not None or time.monotonic() - start > 180:
                    raise RuntimeError(log.read_text()[-1800:])
                try:
                    if request(url + '/health')['status'] == 'ok':
                        break
                except urllib.error.URLError:
                    pass
                time.sleep(.25)
            startup = round(time.monotonic() - start, 3)
            reference = json.loads(Path('scripts/tokens.json').read_text())
            for name, prompt, _ in CASES:
                ids = request(url + '/tokenize', {'content': prompt, 'add_special': False})['tokens']
                decoded = request(url + '/detokenize', {'tokens': ids})['content']
                if ids != reference[name] or decoded != prompt:
                    raise ValueError(f'Tokenizer mismatch on {name}: {ids} {decoded!r}')
            rows = []
            for case in CASES + CASES[:1]:
                row = run_case(url, case)
                print(k, row['id'], repr(row['answer']), row['correct'], flush=True)
                rows.append(row)
            repeat = rows.pop()
            peak = next(line for line in Path(f'/proc/{proc.pid}/status').read_text().splitlines()
                        if line.startswith('VmHWM:')).split()[1]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except sp.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    logs = log.read_text(errors='replace')
    traces = [tuple(map(int, m)) for m in re.findall(
        r'DORY_TRACE layers=(\d+) logits=(\d+) nonfinite=(\d+)', logs)]
    expected = 28 + 24 * k
    if not re.search(rf'n_layer\s+= {expected}\b', logs):
        raise RuntimeError(f'Unexpected layer count, inspect {log}')
    if sum(n > 0 for _, n, _ in traces) < len(CASES) + 1 or any(
            layers != expected or n % 131072 or bad for layers, n, bad in traces):
        raise RuntimeError(f'Check graph traces in {log}: {traces[:5]}')
    buffers = {tag: float(mib) for tag, mib in re.findall(
        r'(KV|RS) buffer size =\s*([\d.]+) MiB', logs)}
    return dict(buffers_MiB=buffers, loops=k, tokenizer_matches=len(CASES), layers=expected, traced_graphs=len(traces),
                finite_logits=sum(t[1] for t in traces), command=args, startup_s=startup, peak_rss_KiB=int(peak), cases=rows,
                repeat_matches=repeat['answer'] == rows[0]['answer'], repeat=repeat)


if __name__ == '__main__':
    digest = sha(MODEL)
    if digest != '9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17':
        raise SystemExit('BF16 SHA-256 mismatch')
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    system=platform.freedesktop_os_release()['PRETTY_NAME'], kernel=platform.release(),
                    cpu=capture('lscpu', '-e=CPU,CORE,MAXMHZ'), memory=capture('free', '-b'),
                    storage=capture('df', '--output=size,avail', '-B1', '.'),
                    power={str(p.parent.name): p.read_text().strip() for p in
                           Path('/sys/class/power_supply').glob('*/online')},
                    governor=Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor').read_text().strip(),
                    compiler=capture('c++', '--version').splitlines()[0],
                    commit=capture('git', '-C', '.local/llama.cpp', 'rev-parse', 'HEAD'),
                    model_sha256=digest, server_sha256=sha(SERVER), prompts_sha256=sha(PROMPTS))
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for k in range(1, 5):
        result = suite(k)
        (OUT / f'k{k}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
