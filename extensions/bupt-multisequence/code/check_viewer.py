"""Offline Firefox acceptance checks for layer selection, model changes, pixel parity and PNG output."""
import tempfile,socket,time,subprocess,os,signal,base64,io,sys,json
from pathlib import Path
from marionette_driver.marionette import Marionette
from insights import *
from design import store
def main():
    root=QA/'viewer';root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:
        with socket.socket() as sd:
            sd.bind(('127.0.0.1',0));port=sd.getsockname()[1]
        Path(profile,'user.js').write_text(f'user_pref("marionette.port", {port});\nuser_pref("app.update.enabled", false);\nuser_pref("browser.shell.checkDefaultBrowser", false);\nuser_pref("datareporting.healthreport.uploadEnabled", false);\n')
        proc=subprocess.Popen(['firefox','--headless','--no-remote','--profile',profile,'--marionette','--width','1510','--height','1100','about:blank'],stdout=(root/'firefox.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
        client=None;records=[]
        try:
            for _ in range(120):
                try:
                    with socket.create_connection(('127.0.0.1',port),timeout=.3):break
                except OSError:time.sleep(.15)
            client=Marionette(host='127.0.0.1',port=port,socket_timeout=180)
            client.start_session()
            client.timeout.page_load=150
            def j(s):return client.execute_script(s,sandbox=None)
            def ready():
                for _ in range(240):
                    state=j('return document.body.dataset.ready')
                    if state=='ok':return j('return document.body.dataset.frame')
                    if state=='failed':break
                    time.sleep(.07)
                raise RuntimeError('Browser could not render this selection')
            def setval(key,val,ev='change'):
                j(f"let el=document.getElementById('{key}');el.value='{val}';el.dispatchEvent(new Event('{ev}'));")
                return ready()
            def click(key):
                j(f"document.getElementById('{key}').click()")
                return ready()
            def screen(name):
                w,i=j("return [document.documentElement.scrollWidth,innerWidth]")
                assert w<=i,(w,i)
                im=Image.open(io.BytesIO(client.screenshot(format='binary')));im.save(root/(name+'.png'))
                im.thumbnail((1010,790));im.save(root/(name+'_thumb.png'))
            def pixels(n,target,color=False):
                a=j("return document.getElementById('v%d').toDataURL().split(',')[1]"%n)
                x=np.array(Image.open(io.BytesIO(base64.b64decode(a))).convert('RGB' if color else 'L'))
                assert x.shape==target.shape and np.array_equal(x,target),(n,x.shape,target.shape,np.max(np.abs(x.astype(float)-target)))
            gray=lambda v:np.rint(255*np.clip(v,0,1)).astype('u1')
            def err(s,k,z):
                cmap=np.rint(colormaps['magma'](np.arange(256))[:,:3]*255).astype('u1')
                return cmap[gray(errors(s,k)[z]*2.5)]
            client.navigate((SLIDES/'逐层对照.html').resolve().as_uri())
            m=examples['median']
            assert ready()==short(m)+'/8/B/D'
            assert f"{who(m,'D'):.4f}" in j("return document.getElementById('mr').innerText")
            screen('desktop')
            for k,key in enumerate(['input','B','D','ref','t2','B','D','flair']):
                if k in (5,6):pixels(k,err(m,key,7),True)
                else:
                    v=label(m)[0] if key=='ref' else aux(m,'FSE') if key=='t2' else aux(m,'FLAIR') if key=='flair' else pred(m,key)
                    pixels(k,gray(v[7]))
            assert '/9/' in click('next') and '/8/' in click('prev')
            click('sl')
            assert f"{cut(m,'D',8):.4f}" in j("return document.getElementById('mr').innerText")
            click('sub')
            for k,t in [('lo','min'),('mid','median'),('hi','max')]:
                assert click(k)==short(examples[t])+'/8/B/D'
            click('swap');assert ready().endswith('/D/B')
            assert setval('leftId','M').endswith('/M/B')
            assert setval('rightId','H4').endswith('/M/H4')
            for i,s in enumerate(IDS):
                z=(i*4)%15
                setval('s',short(s));v=setval('z',str(z+1),'input');assert v==short(s)+f'/{z+1}/M/H4'
                pixels(2,gray(pred(s,'H4')[z]));pixels(6,err(s,'H4',z),True)
                records.append(v)
            setval('z','15','input');assert j("return document.getElementById('next').disabled")
            setval('z','1','input');assert j("return document.getElementById('prev').disabled")
            click('lo')
            for k in METHODS:
                setval('rightId',k);pixels(2,gray(pred(examples['min'],k)[7]))
            click('mid')
            j("let c=document.getElementById('v2'),b=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent('click',{clientX:b.left+b.width/2,clientY:b.top+b.height/2}));")
            assert j("return !document.getElementById('reset').disabled")
            screen('zoom');click('reset');pixels(2,gray(pred(m,'D')[7]))
            raw=j("return makeSheet().toDataURL().split(',')[1]")
            f=root/'export.png';f.write_bytes(base64.b64decode(raw))
            assert Image.open(f).size==(2560,1440)
            im=Image.open(f);im.thumbnail((1000,700));im.save(root/'export_thumb.png')
            client.set_window_rect(width=480,height=1560);time.sleep(.35);screen('mobile')
            store(root/'checks.json',dict(states=records,methods=len(METHODS),type='exact uint8 pixel equality',export_size=[2560,1440],
                tests='panels, cropped and complete views, slice counter, method selection, swapping, cases, errors, responsive layout, PNG'))
            print('All browser checks passed.',flush=True)
        finally:
            if client:
                try:client.delete_session()
                except Exception:pass
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL)
if __name__=='__main__':main()
