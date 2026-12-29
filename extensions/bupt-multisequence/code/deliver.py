"""Project-local exports. Raw clinical sources are not published or added to Git."""
from insights import *
from freeze import FREEZE,LOCK,RLOCK,OUT,SRC,RSRC
from design import sha,store,putcsv
import shutil,zipfile
def hardcopy(src,dest):
    # The refinement cache references unchanged cases via symbolic links.
    # Resolve them before hard-linking so the exported folder can be moved.
    src=Path(src).resolve(strict=True);dest=Path(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.is_symlink():
        if not dest.samefile(src):raise ValueError('Different link target: '+str(dest))
        dest.unlink()
    if dest.exists():
        if dest.samefile(src):return
        if sha(dest)==sha(src):return
        raise ValueError('A different file already exists: '+str(dest))
    try:os.link(src,dest)
    except OSError:shutil.copyfile(src,dest)
def weights():
    rr=[]
    for q in rows('folds'):
        s,m=q['subject'],q['method'];origin=Path(q['weight'])
        dest=WEIGHT/'折外权重'/m/(short(s)+'.pth')
        hardcopy(origin,dest)
        assert sha(dest)==q['sha256']
        rr.append(dict(holdout=short(s),method=m,epochs=q['epochs'],relative=dest.relative_to(WEIGHT).as_posix(),size=dest.stat().st_size,sha256=q['sha256']))
        for f in ('done.json','history.json','config.json','train_snapshots.npz'):
            hardcopy(origin.parent/f,RECORD/'训练分折'/m/short(s)/f)
    for m in ('W','M','R3'):
        base=SRC.parents[1]/m
        for f in ('config.json','history.json','done.json'):hardcopy(base/f,RECORD/'源模型'/m/f)
        f=base/('final.pth' if m=='W' else 'best.pth')
        dest=WEIGHT/'KCL预训练'/(m+'.pth');hardcopy(f,dest)
        rr.append(dict(holdout='KCL',method=m,epochs=js(base/'done.json')['epoch'],relative=dest.relative_to(WEIGHT).as_posix(),size=dest.stat().st_size,sha256=sha(dest)))
    putcsv(WEIGHT/'权重清单.csv',rr)
    assert len(rr)==83
    for s in IDS:
        for f in (PRED/s).glob('*.npy'):hardcopy(f,WEIGHT/'浮点预测'/short(s)/f.name)
        for f in (RES/'maps'/s).iterdir():hardcopy(f,WEIGHT/'误差与掩膜'/short(s)/f.name)
        hardcopy(Path('aux')/(s+'.npz'),WEIGHT/'低场预处理'/short(s)/'low.npz')
        hardcopy(Path('bupt-r2/cache/T1')/(s+'.npz'),WEIGHT/'参考与评分区'/short(s)/'reference.npz')
    print('Exported 80 fold and 3 source weights',sum(q['size'] for q in rr))
def local_evidence():
    def add(src,relative):
        dest=RECORD/relative;dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists() and dest.samefile(src):return
        shutil.copy2(src,dest)
    for fname in ['protocol.md','supplement.md','data/bupt_40.csv']:add(EXT/fname,Path('设计与核验')/Path(fname).name)
    for folder in ['prep','bupt-r2']:
        d=Path('配准')/('首次' if folder=='prep' else '复核')
        for f in (Path(folder)/'geometry').glob('BUPT*.png'):add(f,d/'三向叠图'/f.name)
        for f in (Path(folder)/'geometry').glob('*.csv'):add(f,d/f.name)
        for f in (Path(folder)/'qc/T1').glob('BUPT*'):add(f,d/'变换与叠图'/f.name)
    for f in Path('aux').glob('*.json'):add(f,Path('配准/低场辅助')/f.name)
    for d in ['logs','provenance']:
        for f in Path(d).rglob('*'):
            if f.is_file() and f.suffix in ('.json','.csv','.md','.log','.txt','.sha256','.py'):add(f,Path(d)/f.relative_to(d))
    for f in RES.glob('*.json'):add(f,Path('设计与核验')/f.name)
    for f in Path('qc_aux_initial').glob('*.csv'):add(f,Path('配准/首轮辅助质控')/f.name)
    add('split.json','设计与核验/kcl_split.json');add('aux/registration.csv','配准/低场辅助/registration.csv')
def demo():
    example=examples['median'];dest=CODE/'单例复算';dest.mkdir(parents=True,exist_ok=True)
    files=[]
    for q in ['models.py','kcl_mri/models/__init__.py','kcl_mri/__init__.py']:
        f=(TEAM/'code'/q) if q=='models.py' else EXT.parents[1]/'src'/q
        target=dest/'upstream'/q;target.parent.mkdir(exist_ok=True,parents=True)
        if f.is_file():shutil.copy2(f,target)
        else:target.write_text('')
    for m in ['D','R9']:hardcopy(OUT/m/example/'final.pth',dest/(m+'.pth'))
    for m in ['D','H2','H4']:hardcopy(PRED/example/(m+'.npy'),dest/('expected_'+m+'.npy'))
    low=dest/'low.npz'
    with np.load('aux/'+example+'.npz') as f:np.savez_compressed(low,**{k:f[k] for k in ['MSSE','FSE','FLAIR','z']})
    shutil.copy2(EXT/'code/replay.py',dest/'replay.py')
    store(dest/'demo.json',dict(example=short(example),subject=example,protocol=sha(LOCK),sha256={f.name:sha(f) for f in dest.iterdir() if f.suffix in ('.pth','.npz','.npy') and not f.name.startswith('replayed')}))
    (dest/'README.md').write_text(f'''# 复算一个完整留出对象

本例是 {short(example)}，在 D 减 B 的整人 SSIM 差中最接近中位数。两份权重均未用该人训练。压缩包只附处理过的低场三序列、层号、两份折外权重和三个已存输出。复算不需要 3 T 参考、掩膜或网络连接。示例只供课堂复核，请勿上传到公共仓库。

解压后进入本目录。使用 Python 3.10、NumPy 1.26.4 和 PyTorch 2.6.0。未装环境时先安装 NumPy 和适合当前平台的 PyTorch。保留 upstream 文件夹，它含小组仓库 16b9a8f 的 U-Net 和 Restore 网络定义。

```bash
python replay.py --device cpu --expected expected_H4.npy
python replay.py --device cpu --no-flip --output replayed_H2.npy --expected expected_H2.npy
python replay.py --device cpu --weights D.pth --no-flip --output replayed_D.npy --expected expected_D.npy
```

用显卡时把 cpu 改成 cuda。第一条生成 H4，先分别运行 D、R9 及其水平翻转还原，再将四路等权平均。第二条生成 H2，即 D 与 R9 原向等权平均。第三条生成 D。输出形状为 15 × 256 × 256，按层、行、列排列，图像上方为前侧。命令打印和保存最大、平均绝对差。CPU、CUDA 内核和硬件精度不同会产生小数值差异。expected 文件是已保存的预测，仅用于生成后的逐像素核验。

本例不能替代 10 人留一实验的平均结果。请勿将不同留出折的权重混合预测同一训练样本。所有输出仅用于课程实验。
''')
    print('Example',short(example))
def public():
    dest=EXT/'tables';dest.mkdir(exist_ok=True)
    for key in ['means','method_intervals','contrasts','sensitivity','sample_protocol']:
        shutil.copyfile(TAB/(key+'.csv'),dest/(key+'.csv'))
    shutil.copyfile(TEAM/'tables/transfer.csv',dest/'group_transfer.csv')
    putcsv(dest/'report_summary.csv',list(display_rows()))
    # Anonymous numeric rows have an independent order. No scan IDs, private folders, images or voxel arrays.
    suffix=['Q%02d'%i for i in range(1,len(IDS)+1)]
    names=dict(zip(np.random.default_rng(36977).permutation(IDS),suffix))
    q=[dict(participant=names[r['subject']],method=r['method'],**{k:float(r[k]) for k in METRICS}) for r in rows('person')]
    putcsv(dest/'scores.csv',sorted(q,key=lambda r:(r['participant'],r['method'])))
    raw=js(LOCK);rx=js(RLOCK)
    store(dest/'provenance.json',dict(base=raw['parent'],python=raw['environment'],protocol=raw['protocol'],
       supplementary=rx['protocol'],pretraining_M=raw['source'],pretraining_R3=rx['source'],main_lock=sha(LOCK),
       independent_lock=sha(RLOCK),freeze=sha(FREEZE),freeze_utc=js(FREEZE)['utc'],scored_utc=js(RES/'scored.json')['utc'],
       metric_max_abs_error=js(RES/'scored.json')['worst'],bootstrap_seed=20261227,
       pretraining={k:{n:v for n,v in js(SRC.parents[1]/k/'done.json').items() if n in ('scores','ran','epoch')} for k in ('W','M','R3')}))
    print('Public extension has no images or subject paths')
if __name__=='__main__':
    for x in sys.argv[1:]:{'evidence':local_evidence,'weights':weights,'demo':demo,'public':public}[x]()
