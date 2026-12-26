"""Restore the archived arrays and tables to a fresh results/ directory."""
from pathlib import Path
from hashlib import sha256
import zipfile
def restore():
    for line in Path('SHA256SUMS').read_text().splitlines():
        h,name=line.split()
        if sha256(Path(name).read_bytes()).hexdigest()!=h:raise ValueError(name)
    root=Path('results');root.mkdir(exist_ok=True)
    def put(name,data):
        dest=root/name
        if dest.exists() and dest.read_bytes()!=data:
            raise FileExistsError(f'Different existing file {dest}. Use a fresh directory.')
        if not dest.exists():dest.write_bytes(data)
    for pack in ['summaries.zip','auxiliary.zip']:
        with zipfile.ZipFile(pack) as f:
            for name in f.namelist():
                if Path(name).name!=name or Path(name).suffix not in ('.csv','.json','.npz'):raise ValueError(name)
                put(name,f.read(name))
    put('test.npz',Path('test.npz').read_bytes())
    print('Restored archived numerical outputs to results/')
if __name__=='__main__':restore()
