"""Package derived calibration data separately so model loaders see only inference GGUFs."""
from pathlib import Path
import hashlib
import json
import zipfile

root = Path('.local/v06')
matrix = root/'combined-select.gguf'
report = json.loads((root/'imatrix-select.json').read_text())
assert hashlib.sha256(matrix.read_bytes()).hexdigest() == report['combined_sha256']
files = [matrix, root/'imatrix-select.json', Path('.local/LICENSE.OpenMDW-1.1'),
         Path('LICENSE'), Path('results/v06/CALIBRATION.md'), Path('calibration/v6.txt'),
         Path('scripts/calibrate-v06.sh'), Path('scripts/quantize-v06.sh'), Path('scripts/combine-imatrix.py')]
with zipfile.ZipFile(root/'dory-x2-imatrix-v06.zip','w') as archive:
    for path in files:
        entry = zipfile.ZipInfo(path.name)
        archive.writestr(entry,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
