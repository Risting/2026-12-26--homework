"""Restore URI annotations after LO export when the renderer only retains hyperlink styles."""
from pathlib import Path
import fitz,zipfile,sys
from lxml import etree as ET
def repair(folder):
    filename=folder/'北邮多序列实验报告.pdf';input=filename.with_suffix('.docx')
    with zipfile.ZipFile(input) as z:
        uris={x.attrib['Id']:x.attrib['Target'] for x in ET.fromstring(z.read('word/_rels/document.xml.rels')) if x.attrib['Type'].endswith('/hyperlink')}
        root=ET.fromstring(z.read('word/document.xml'))
        ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
        h=root.findall('.//w:hyperlink',ns)
        urls=[uris[x.attrib['{'+ns['r']+'}id']] for x in h]
    assert len(urls)==4
    d=fitz.open(filename);assert 10<=len(d)<=15
    page=d[-1];links=page.get_links()
    if not links:
        spans=[s for b in page.get_text('dict')['blocks'] for l in b.get('lines',[]) for s in l['spans'] if s['color']==int('007367',16) and abs(s['size']-9)<.25 and s['text'].strip()]
        yy=sorted({round(s['bbox'][1]) for s in spans})
        if len(yy)>4:yy=yy[-4:]
        assert len(yy)==4,yy
        for y,url in zip(yy,urls):
            rect=fitz.Rect()
            for s in spans:
                if round(s['bbox'][1])==y:rect |= fitz.Rect(s['bbox'])
            assert rect.width>20
            page.insert_link({'kind':fitz.LINK_URI,'from':rect,'uri':url})
        tmp=filename.with_suffix('.new.pdf')
        d.save(tmp,garbage=4,deflate=True)
        d.close();tmp.replace(filename)
    else:d.close()
    with fitz.open(filename) as d:
        links=d[-1].get_links();assert {a.get('uri','') for a in links}==set(urls)
        assert len([k for k in d.get_toc() if k[0]==1])==len(d)
        print('Verified PDF contents',len(d),'pages,',len(links),'clickable references')
if __name__=='__main__':repair(Path(sys.argv[1]))
