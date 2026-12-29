"""Render full-resolution NIfTIs and the offline layer browser; never rescore 8-bit displays."""
from layout import *
from design import putcsv,sha
import io,base64
import nibabel as nib
from concurrent.futures import ProcessPoolExecutor
ATLAS=TEMP/'atlas'
OUTN=WEIGHT/'NIfTI'
def atlas_png(x,mult=1):
    assert x.shape==(15,256,256)
    a=np.rint(np.clip(x*mult,0,1)*255).astype('u1')
    a=a.reshape(3,5,256,256).transpose(0,2,1,3).reshape(768,1280)
    mem=io.BytesIO();Image.fromarray(a,'L').save(mem,format='PNG',compress_level=3)
    return base64.b64encode(mem.getvalue()).decode('ascii')
def volume(sid):
    q=js('bupt-r2/qc/T1/'+sid+'.json')
    low=np.array(q['low_affine'])@np.array(q['output_xyz_to_low_voxel'])
    assert np.allclose(low[:3,:3],np.diag([1,1,9]),atol=1e-3) and q['slice_indices']==list(range(15))
    dest=OUTN/short(sid);dest.mkdir(exist_ok=True,parents=True)
    y,m,z=label(sid);allmaps={'ref':y,'t2':aux(sid,'FSE'),'flair':aux(sid,'FLAIR'),
        'mask':m.astype('u1'),**{k:pred(sid,k) for k in METHODS}}
    rows=[]
    for k,x in allmaps.items():
        # Cache is z,y,x, anterior at top. NIfTI is RAS xyz; invert the array display transform.
        arr=np.ascontiguousarray(x[:,::-1,:].transpose(2,1,0))
        nf=nib.Nifti1Image(arr,low);nf.set_qform(low,code=1);nf.set_sform(low,code=1)
        nf.header.set_xyzt_units('mm');nf.header['descrip']=('BUPT coursework / MSSE grid / '+k+' / research illustration').encode()
        path=dest/(short(sid)+'_'+k+'.nii.gz')
        nib.save(nf,path);im=nib.load(path)
        assert nib.aff2axcodes(im.affine)==('R','A','S') and np.allclose(im.affine,low,atol=1e-4)
        assert np.array_equal(np.asanyarray(im.dataobj).transpose(2,1,0)[:,::-1],x)
        rows.append(dict(subject=short(sid),name=k,file=path.relative_to(OUTN).as_posix(),sha256=sha(path),
                        shape='256x256x15',spacing_mm='1x1x9',kind='reference' if k=='ref' else 'mask' if k=='mask' else 'low' if k in ('input','t2','flair') else 'synthetic'))
    print('Verified',short(sid),len(rows),'NIfTI',flush=True)
    return rows
def atlas(sid):
    y,m,z=label(sid)
    allmaps={'ref':y,'t2':aux(sid,'FSE'),'flair':aux(sid,'FLAIR'),**{k:pred(sid,k) for k in METHODS}}
    with (ATLAS/(short(sid)+'.part')).open('w') as fp:
        for key,arr in allmaps.items():
            def emit(k,x,v=1):
                fp.write(f'<script type="application/octet-stream" id="atlas_{short(sid)}_{k}">'+atlas_png(x,v)+'</script>\n')
            emit(key,arr)
            if key in METHODS:emit('err_'+key,errors(sid,key),2.5)
    print('Encoded',short(sid),flush=True)
def viewer():
    import shutil
    columns=('ssim','psnr','mae')
    p={(r['subject'],r['method']):[num(r,k) for k in columns] for r in rows('person')}
    t={(r['subject'],r['method'],int(r['slice'])):[num(r,k) for k in columns] for r in rows('slice')}
    peo={short(s):{k:[p[s,k]]+[t[s,k,i] for i in range(1,16)] for k in METHODS} for s in IDS}
    names={k:(f'{k} · '+LAB[k] if k in ALL else LAB[k]) for k in METHODS}
    names.update({'mix4':'mix4 · 四路均值','mix8':'mix8 · 四路含翻转','H2':'H2 · 双路均值','H4':'H4 · 双路含翻转',
                  'Dflip':'D · 含翻转','R9flip':'R9 · 含翻转','zero':'直接推断 · 复核','M':'单层 T1 · 复核','input':'低场 T1'})
    lut=np.rint(colormaps['magma'](np.arange(256))[:,:3]*255).astype('u1').tolist()
    meta=dict(ids=list(peo),names=names,people=peo,methods=METHODS,lut=lut,
              examples={r['type']:short(r['subject']) for r in rows('cases')})
    a,b=(EXT/'code/viewer_template.html').read_text().replace('__METADATA__',json.dumps(meta,ensure_ascii=False,allow_nan=False,separators=(',',':'))).split('<!--ATLAS-->')
    path=SLIDES/'逐层对照.html'
    with path.open('w') as fp:
        fp.write(a)
        for s in IDS:
            with (ATLAS/(short(s)+'.part')).open() as chunk:shutil.copyfileobj(chunk,fp)
        fp.write(b)
    print(path.name,'bytes',path.stat().st_size,flush=True)
def main(mode):
    assert (RES/'summary.json').exists()
    ATLAS.mkdir(exist_ok=True,parents=True)
    if mode in ['all','volume']:
        with ProcessPoolExecutor(4) as p:r=list(p.map(volume,IDS))
        putcsv(OUTN/'manifest.csv',sum(r,[]))
    if mode in ['all','html']:
        with ProcessPoolExecutor(4) as p:list(p.map(atlas,IDS))
    if mode in ['all','html','refresh']:viewer()
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'all')
