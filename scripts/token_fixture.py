"""Regenerate the reference token IDs with Hugging Face tokenizers."""
import json
from pathlib import Path
from urllib.request import urlopen
from tokenizers import Tokenizer

rev = 'd6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be'
url = f'https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/resolve/{rev}/tokenizer.json'
with urlopen(url, timeout=60) as response:
    tokenizer = Tokenizer.from_str(response.read().decode())
if not hasattr(tokenizer, "encode"):
    tokenizer = tokenizer.compile()
cases = json.loads(Path('scripts/prompts.json').read_text())
fixture = {name: tokenizer.encode(text, add_special_tokens=False).ids for name, text, _ in cases}
Path('scripts/tokens.json').write_text(json.dumps(fixture, indent=1) + '\n')
