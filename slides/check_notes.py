"""Verify the saved PowerPoint contains speaking cues, source notes and bullets."""
import sys
import zipfile
import xml.etree.ElementTree as ET

with zipfile.ZipFile(sys.argv[1]) as archive:
    for i in range(1, int(sys.argv[2]) + 1):
        xml = ET.fromstring(archive.read(f'ppt/notesSlides/notesSlide{i}.xml'))
        paragraphs = [p for p in xml.iter() if p.tag.endswith('}p')]
        texts = [''.join(t.text or '' for t in p.findall('.//{*}t')) for p in paragraphs]
        n, s = texts.index('Notes'), texts.index('Sources')
        assert s >= n+4 and texts[s-2:s] == ['', ''], (i, texts)
        for k in [n, s]:
            assert any(t.get('b') in ('1', 'true') for t in paragraphs[k].iter()), (i, k)
            assert any(t.tag.endswith('}buChar') for t in paragraphs[k+1].iter()), (i, k)
    print('All slide notes verified.')
