"""Independent input construction and all 80 single-branch forward passes against the saved arrays."""
from freeze import *
from replay import replay,channels
def main(w):
    assert (RES/'inferred.json').exists()
    torch.set_num_threads(2)
    out=[]
    for s in IDS[w::2]:
        path=Path('aux')/(s+'.npz')
        for k in ALL:
            p,meta=replay(path,[OUT/k/s/'final.pth'],'cuda',False)
            v=np.load(PRED/s/(k+'.npy'))
            err=np.abs(p-v)
            assert meta['holdout']==s and meta['models']==[k] and err.max()<1e-5
            out.append(dict(subject=s,method=k,max_abs=float(err.max()),mean_abs=float(err.mean())))
        print(s,'all 8 weights checked')
    putcsv(TAB/f'replay_{w}.csv',out)
if __name__=='__main__':main(int(sys.argv[1]))
