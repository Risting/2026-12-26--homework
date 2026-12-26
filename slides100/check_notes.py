"""Verify notes, method labels, aggregate reporting and embedded chart sources."""
import io
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from openpyxl import load_workbook

with zipfile.ZipFile(sys.argv[1]) as archive:
    full_deck = int(sys.argv[2]) == 12
    content = []
    for i in range(1, int(sys.argv[2]) + 1):
        slide = ET.fromstring(archive.read(f'ppt/slides/slide{i}.xml'))
        body = '\n'.join(t.text or '' for t in slide.findall('.//{*}t'))
        assert not re.search(r'[ABCD]\s*组|示例|案例|情景|工程|HYPE|epoch12|第 12 轮|服务器|脚本|显卡',body), (i,body)
        content.append(body)
        xml = ET.fromstring(archive.read(f'ppt/notesSlides/notesSlide{i}.xml'))
        paragraphs = [p for p in xml.iter() if p.tag.endswith('}p')]
        texts = [''.join(t.text or '' for t in p.findall('.//{*}t')) for p in paragraphs]
        n, s = texts.index('Notes'), texts.index('Sources')
        assert s >= n+4 and texts[s-2:s] == ['', ''], (i, texts)
        for k in [n, s]:
            assert any(t.get('b') in ('1', 'true') for t in paragraphs[k].iter()), (i, k)
            assert any(t.tag.endswith('}buChar') for t in paragraphs[k+1].iter()), (i, k)
    if full_deck:
        for slide_num in (4,6,7,8,9,10):
            for name in ('L1 重建','条件对抗','感知约束','结构约束'):
                assert name in content[slide_num-1], (slide_num,name)
        assert '100 轮' in content[6]
        assert '迁移微调' in content[10]
    books = [k for k in archive.namelist() if k.endswith(".xlsx")]
    assert len(books) == (3 if full_deck else 1)
    for k in books:
        sheet = load_workbook(io.BytesIO(archive.read(k)), read_only=True).active
        assert sheet.cell(sheet.max_row, 1).value.startswith("来源  ")
    print('All slide notes, text and chart sources verified.')
