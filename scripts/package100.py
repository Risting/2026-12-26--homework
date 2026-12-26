"""Export a source and experiment snapshot without private Git history or model files."""
from pathlib import Path
import hashlib
import subprocess
import zipfile
import sys

P = Path(__file__).resolve().parents[1]
A = P / 'artifacts'
PATTERNS = [
    'manifests/scans.json','qc/*/summary.csv','qc_v1/*/summary.csv',
    'qc/T1/sub-HYPE00_stages.png','qc/T1/sub-HYPE03_stages.png',
    'qc/T1/sub-HYPE06_overlay.png','qc/T1/sub-HYPE13_overlay.png',
    'slides/unconstrained_T1_sub-HYPE13*','slides/sub-HYPE*_GE_*.png',
    'logs/train*.log','logs/tests.log','logs/reload.log','logs/evaluate.log',
    'runs/*/*.json','runs/*/*.csv','results/*.json','results/*.csv','results/figures/*.png',
    'continuation/*/*.json','continuation/*/*.csv','continuation/*.json',
    'continuation/*.csv','continuation/run.log','continuation/SHA256SUMS',
    'epoch100/*/*.csv','epoch100/*/*.json','epoch100/run.log',
    'epoch100/results/figures/*.png','epoch100/results/panels.npz','epoch100/weights/SHA256SUMS',
    'submission/KCL-MRI-report.pdf','submission/KCL-MRI-slides.pptx',
    'epoch100/submission/KCL-MRI-report-100epochs.pdf',
    'epoch100/submission/KCL-MRI-slides-100epochs.pptx',
]


def release_files():
    source = subprocess.check_output(['git','ls-files','-z'],cwd=P).decode('utf-8')
    files = {P/n for n in source.split('\0') if n and
             (n.split('/')[0] in {'docs','env','src','tests','scripts','splits','slides','slides100','report','report100'}
              or n in {'README.md','EXPERIMENT.md','RUN100.md','.gitignore','.gitattributes','pyproject.toml'})}
    for pattern in PATTERNS:
        files.update(p for p in A.glob(pattern) if p.is_file())
    for p in files:
        if p.is_symlink() or p.suffix.lower() in {'.pth','.pt','.npy','.nii','.gz','.tar','.zip','.bundle','.whl'}:
            raise ValueError('Unexpected release entry '+str(p))
        if p.suffix=='.npz' and p.name!='panels.npz': raise ValueError(p)
    return sorted(files)


def package(initial=False):
    for script in ['inspect_results.py','check_continuation.py','check100.py']:
        subprocess.run([sys.executable,'-B',str(P/'scripts'/script)],check=True,cwd=P)
    out = A/'transfer'/('KCL-course-final.zip' if initial else 'KCL-100epochs.zip')
    out.parent.mkdir(exist_ok=True,parents=True)
    tmp=out.with_suffix('.assembling')
    rows={}
    focus = 'artifacts/submission' if initial else 'artifacts/epoch100/submission'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in release_files():
            key='code/'+path.relative_to(P).as_posix()
            data=path.read_bytes()
            z.writestr(key,data)
            rows[key]=hashlib.sha256(data).hexdigest()
        z.writestr('RELEASE.txt','Read code/README.md and code/docs/实验说明.md.\n'
                   f'Entry report and slides: code/{focus}/\n'
                   'The two training stages and continuation logs are included. '
                   'Raw volumes, model files, optimizer state and private Git history are excluded.\n')
        z.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in sorted(rows.items())))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        for key,digest in rows.items():
            assert hashlib.sha256(z.read(key)).hexdigest()==digest
    tmp.replace(out)
    print('Verified',len(rows),'files in',out)


if __name__=='__main__':
    package()
