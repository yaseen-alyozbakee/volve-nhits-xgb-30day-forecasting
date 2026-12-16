"""Record or verify file-content hashes of the research delivery."""
from pathlib import Path
import hashlib,json,argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parents[1];manifest=root/'delivery_manifest.json'
    if a.verify:
        m=json.loads(manifest.read_text())
        bad=[name for name,h in m['files'].items() if not (root/name).exists() or hashlib.sha256((root/name).read_bytes()).hexdigest()!=h]
        if bad:raise RuntimeError('Changed/missing package files: '+str(bad))
        print(json.dumps(dict(status='passed',verified_files=len(m['files']))))
    else:
        files={x.relative_to(root).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted(root.rglob('*'))
               if x.is_file() and '__pycache__' not in x.parts and x!=manifest}
        manifest.write_text(json.dumps(dict(files=files,excludes=['__pycache__','delivery_manifest.json']),indent=2),encoding='utf8')
        print(json.dumps(dict(manifest_files=len(files))))

if __name__=='__main__':main()
