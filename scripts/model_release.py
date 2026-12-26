"""Prepare and optionally publish only verified inference weights (modelscope-hub 0.7.3)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import os
import shutil
import tempfile
import time

NAMES = {"A": "t1-l1", "B": "t1-conditional-gan", "C": "t1-perceptual-gan",
         "D": "t1-structural", "T2": "t2-transfer"}
ZH = {"A": "T1 像素重建", "B": "T1 条件对抗", "C": "T1 感知约束",
      "D": "T1 结构约束", "T2": "T2 迁移微调"}


def sha(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def manifest(base):
    frozen = json.loads((base/'results/freeze.json').read_text())
    with (base/'results/summary.csv').open(encoding='utf-8-sig', newline='') as f:
        scores = {(r['method'], r['checkpoint']):r for r in csv.DictReader(f)}
    items = []
    for method, name in NAMES.items():
        for kind in ['best', 'epoch100']:
            epoch = frozen['validation'][method]['epoch'] if kind == 'best' else 100
            key = f'artifacts/epoch100/{method}/{kind}.pth'
            score = scores[method,kind]
            assert int(score['epoch']) == epoch
            items.append(dict(file=f'weights/{name}-e{epoch:03d}.pth', source=key,
                              sha256=frozen['sha256'][key], method=method, epoch=epoch,
                              selection=kind, test={k:float(score[k]) for k in ['ssim','mae','psnr']}))
    assert len({(i['file'],i['sha256']) for i in items}) == len({i['file'] for i in items})
    return items


def prepare(base, target, metadata_only):
    items = manifest(base)
    target.mkdir(parents=True, exist_ok=True)
    (target/'weights').mkdir(exist_ok=True)
    listing = []
    rows = []
    for name, item in {i['file']:i for i in items}.items():
        dest = target/name
        expected = item['sha256']
        if not metadata_only:
            src = base/item['method']/(item['selection']+'.pth')
            assert sha(src)==expected, src.name
            if not dest.exists():
                try:
                    os.link(src,dest)
                except OSError:
                    shutil.copyfile(src,dest)
            assert sha(dest)==expected, name
        listing.append(f'{expected}  {name}')
        s=item['test']
        tags = ['验证选定' if i['selection']=='best' else '末轮' for i in items if i['file']==name]
        rows.append(f"| {ZH[item['method']]} | {'、'.join(tags)} | {item['epoch']} | "
                    f"{s['ssim']:.5f} | {s['psnr']:.2f} | {s['mae']:.5f} | `{name}` |")
    (target/'SHA256SUMS').write_text('\n'.join(listing)+'\n',encoding='utf-8')
    (target/'checkpoints.json').write_text(json.dumps(items,indent=2)+'\n',encoding='utf-8')
    (target/'configuration.json').write_text(json.dumps({
        'framework':'pytorch','architecture':'UNet','channels':1,'image_size':256,
        'data_range':[0,1],'input_field_t':.064,'target_field_t':3,
        'checkpoint_format':'torch.save','state_dict_key':'model',
        'recommended_t1':'weights/t1-structural-e092.pth',
        'recommended_t2':'weights/t2-transfer-e090.pth'},indent=2)+'\n',encoding='utf-8')
    card = """---
frameworks:
- Pytorch
tags:
- MRI
- U-Net
- image-to-image
---

# 64 mT 至 3 T 脑磁共振图像合成

基于 KCL 公开数据集 [OpenNeuro ds006557](https://openneuro.org/datasets/ds006557) 的配对轴位重建实验。共 23 人，按 16 人训练、3 人验证、4 人测试固定划分。T1 的四种训练目标共用 10 轮初始化，各自训练 100 轮。T2 从 T1 像素重建的第 20 轮初始化，独立微调 100 轮。

## 权重选择与评价

T1 结构相似性优先时选第 92 轮结构约束模型，像素误差优先时选第 100 轮像素重建模型。T2 选第 90 轮。每两轮验证一次，验证 SSIM 距最高值不超过 0.001 时优先较低 MAE。表中数值是同一批 4 名测试者的等权均值。重复使用过这批测试受试者，结果仅描述此公开队列。

| 模型 | 选择 | 轮次 | SSIM | PSNR（dB） | MAE | 权重 |
|---|---|---:|---:|---:|---:|---|
""" + '\n'.join(rows) + """

## 加载和使用

每份文件是单通道 U-Net 生成器权重与轮次、方法、验证指标。使用 PyTorch 2.7.1 的 `torch.load(path, map_location="cpu", weights_only=True)` 读取，取返回值的 `model` 字段，按配套源码 `kcl_mri.models.UNet` 严格载入。生成器有 54,408,385 个参数，推断不使用判别器或 VGG16。

下载后，在模型目录运行 `sha256sum -c SHA256SUMS` 核对文件。进入实验代码仓库，激活配套环境，设置低场轴位 NIfTI 路径 `LOW_FILE` 和模型目录绝对路径 `MODEL_DIR`，运行下列命令。

```bash
PYTHONPATH=src python -m kcl_mri.infer --low "$LOW_FILE" --checkpoint "$MODEL_DIR/weights/t1-structural-e092.pth" --out prediction.npz
```

输出为形状为层数 × 256 × 256 的归一化二维图像及空间映射，保留低场采样层位。训练和推断均包含低场前景提取、去噪及强度标准化。输出没有经过病变保真度、其他设备或 0.2 T 数据验证，仅用于教学与研究，不用于诊断。
"""
    (target/'README.md').write_text(card, encoding='utf-8')
    print('Prepared',len(rows),'distinct generator checkpoints for',len(items),'comparisons',flush=True)


def publish(repo, target):
    from modelscope_hub import HubApi
    api = HubApi()
    user = api.whoami()
    if user.username.casefold() != repo.split('/')[0].casefold():
        raise RuntimeError('The signed-in user does not own this dataset')
    info=api.get_dataset(repo)
    if info.get('private') is not False or info.get('id') != repo:
        raise RuntimeError('Expected an existing public dataset at the exact requested path')
    print('Confirmed existing public dataset',repo,flush=True)
    prefix='KCL-MRI'
    local={prefix+'/'+p.relative_to(target).as_posix():p for p in target.rglob('*') if p.is_file()}
    existing={p.path:p for p in api.list_repo_files(repo,'dataset') if not p.is_dir}
    print('Pre-existing paths',sorted(existing),flush=True)
    for name, path in existing.items():
        if name in local and path.sha256 != sha(local[name]):
            raise RuntimeError('Remote file conflict '+name)
    print('Uploading',len(local),'files',flush=True)
    api.upload_folder(repo,'dataset',target,path_in_repo=prefix,commit_message='Add reproducible 64 mT to 3 T MRI generators and metrics',
                      max_workers=3,disable_tqdm=True,use_cache=False,sync_remote_repo=False)
    for delay in (0,3,10,20):
        time.sleep(delay)
        meta={p.path:p for p in api.list_repo_files(repo,'dataset') if not p.is_dir}
        if local.keys()<=meta.keys(): break
    assert local.keys()<=meta.keys(),sorted(local.keys()-meta.keys())
    with tempfile.TemporaryDirectory(dir=target.parent) as td:
        for name,p in local.items():
            data=meta[name]
            digest=sha(p)
            remote_sha=data.sha256 or (data.lfs or {}).get('sha256')
            if remote_sha != digest or data.size != p.stat().st_size:
                tmp=api.download_file(repo,'dataset',name,local_dir=td,force=True,expected_sha256=digest)
                assert sha(Path(tmp))==digest, name
            print('Verified',name,digest[:12],flush=True)
    for name,item in existing.items():
        assert name in meta and item.blob_id==meta[name].blob_id
    print('PUBLIC_DATASET_VERIFIED',repo,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=Path('artifacts/epoch100'))
    parser.add_argument('--metadata-only',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--publish',metavar='OWNER/REPO')
    args=parser.parse_args()
    if args.publish and args.metadata_only: parser.error('Cannot upload metadata only')
    if args.out.exists() and any(args.out.iterdir()): parser.error('Use an empty staging directory')
    prepare(args.base,args.out,args.metadata_only)
    if args.publish: publish(args.publish,args.out)
