"""Install downloaded release assets without replacing earlier experiments."""
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assets = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / 'assets'
data = ROOT.parent / 'data' / 'd2'


def verify(folder, manifest):
    for row in (ROOT / 'release' / manifest).read_text().splitlines():
        expected, name = row.split()
        with (folder / name).open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != expected:
                raise SystemExit(f'Checksum mismatch for {name}')


verify(assets, 'SHA256SUMS_assets.txt')
data.mkdir(parents=True, exist_ok=True)
for line in (ROOT / 'release/SHA256SUMS_data.txt').read_text().splitlines():
    name = line.split()[1]
    dst = data / name
    if dst.exists():
        continue
    parts = [f'{name}.part{i}' for i in range(1, 4)] if name == 'd2_id.h5' else [name]
    temp = dst.with_suffix(dst.suffix + '.partial')
    with temp.open('xb') as out:
        for part in parts:
            with (assets / part).open('rb') as source:
                shutil.copyfileobj(source, out, 8 * 1024**2)
    temp.rename(dst)
verify(data, 'SHA256SUMS_data.txt')
with zipfile.ZipFile(assets / 'main-models.zip') as archive:
    for item in archive.namelist():
        dest = (ROOT / item).resolve()
        if not dest.is_relative_to(ROOT / 'outputs' / 'd2nn'):
            raise SystemExit('Unexpected model path')
        if dest.exists():
            if dest.read_bytes() != archive.read(item):
                raise SystemExit(f'Existing run differs at {dest}')
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(item) as source, dest.open('xb') as out:
            shutil.copyfileobj(source, out)
print('Dataset and main models verified and installed.')
