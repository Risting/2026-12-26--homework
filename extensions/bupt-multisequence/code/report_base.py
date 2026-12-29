"""Word production: stable A4 pages, explanatory captions, native tables, source links."""
from pathlib import Path
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as VA, WD_TABLE_ALIGNMENT as TA
from docx.oxml import OxmlElement as O
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_TAB_ALIGNMENT as TAB_STOP
from insights import *
from design import SRC,OUT,js,LOCK
from freeze import FREEZE
from datetime import datetime
def text_style(r,size=10.6,c=INK,b=False,font='Noto Sans CJK SC'):
    r.font.name=font;r.font.size=Pt(size);r.font.bold=b;r.font.color.rgb=RGBColor.from_string(c.lstrip('#'))
    f=r._element.get_or_add_rPr().rFonts;f.set(qn('w:eastAsia'),font)
    xp=O('w:lang');xp.set(qn('w:val'),'en-US');xp.set(qn('w:eastAsia'),'zh-CN');r._element.get_or_add_rPr().append(xp)
    return r
def paragraph(p,line=17,before=0,after=0,align='left'):
    f=p.paragraph_format;f.line_spacing=Pt(line);f.space_before=Pt(before);f.space_after=Pt(after);f.keep_with_next=False;f.keep_together=True;f.widow_control=False
    p.alignment={'left':Align.LEFT,'center':Align.CENTER,'right':Align.RIGHT}[align]
    return p
def set_bg(cell,c):
    x=O('w:shd');x.set(qn('w:fill'),c.strip('#'));cell._tc.get_or_add_tcPr().append(x)
def border(p,where,c):
    b=O('w:pBdr');v=O('w:'+where)
    for k,x in dict(val='single',sz='7',space='6',color=c.strip('#')).items():v.set(qn('w:'+k),x)
    b.append(v);p._element.get_or_add_pPr().append(b)
def hyperlink(p,t,url,size=9.1):
    rel=p.part.relate_to(url,RT.HYPERLINK,is_external=True)
    link=O('w:hyperlink');link.set(qn('r:id'),rel);r=text_style(p.add_run(t),size,TEAL)
    r.font.underline=True;link.append(r._r);p._p.append(link)
def field(p,cmd):
    r=text_style(p.add_run(''),9,NOTE)
    e=O('w:fldSimple');e.set(qn('w:instr'),cmd);p._element.append(e)
def trim(p):
    ppr=p._p.get_or_add_pPr()
    for k in ['snapToGrid','autoSpaceDE','autoSpaceDN']:
        a=O('w:'+k);a.set(qn('w:val'),'0');ppr.append(a)
class Report:
    def __init__(self):
        self.doc=Document();d=self.doc
        sec=d.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7);sec.left_margin=Cm(2.05);sec.right_margin=Cm(2.05)
        sec.top_margin=Cm(2.0);sec.bottom_margin=Cm(1.9);sec.header_distance=Cm(.85);sec.footer_distance=Cm(.82)
        self.width=16.9;self.page_no=0
        normal=d.styles['Normal'];normal.font.name=CN;normal.font.size=Pt(10.5)
        normal._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),CN);normal.paragraph_format.line_spacing=Pt(17)
        for el in sec._sectPr.findall(qn('w:docGrid')):sec._sectPr.remove(el)
        for target,head in [(sec.header,True),(sec.footer,False)]:
            p=paragraph(target.paragraphs[0],14);p.paragraph_format.tab_stops.add_tab_stop(Cm(self.width-.05),TAB_STOP.RIGHT)
            if head:
                text_style(p.add_run('智能医学影像技术实验     /     2026 秋'),9,TEAL,True)
                text_style(p.add_run('\t跨场强脑 MRI 生成     ·     小组实验扩展'),9,NOTE);border(p,'bottom',GRID)
            else:
                text_style(p.add_run('北邮公开配对数据     /     0.2 T → 3 T     ·     基于小组仓库 16b9a8f'),8.5,NOTE)
                text_style(p.add_run('\t'),9,NOTE);field(p,'PAGE');text_style(p.add_run('   /   '),8.5,NOTE);field(p,'NUMPAGES');border(p,'top',GRID)
        props=d.core_properties;props.title='北邮 0.2 T 脑 MRI 的邻层与多序列融合';props.author='智能医学影像技术实验小组';props.subject='公开配对数据实验'
        props.comments='';props.keywords='MRI, KCL, 0.2 T, 3 T, U-Net'
    def para(self,t,size=10.5,c=INK,b=False,line=17.8,before=0,after=5,align='left',style=None):
        p=paragraph(self.doc.add_paragraph(style=style),line,before,after,align);trim(p)
        text_style(p.add_run(t),size,c,b);return p
    def page(self,label,title,summary):
        self.page_no+=1
        p=self.para('%02d     /     '%self.page_no+label,10,TEAL,True,16,0,4)
        if self.page_no>1:p.paragraph_format.page_break_before=True
        self.para(title,20,INK,True,32,0,7,style='Heading 1')
        self.para(summary,11.1,TEXT,False,18,0,11)
    def h(self,t):self.para(t,12.2,TEAL,True,21,6,3,style='Heading 2')
    def small(self,t):self.para(t,9.1,NOTE,False,15,3,6)
    def note(self,label,t):
        self.h(label);self.para(t)
    def lead(self,t):
        p=self.para(t,11,TEAL,True,19,9,3);border(p,'top',GRID)
    def image(self,key,caption='',width=16.3):
        path=next(FIG.glob(f'{int(key):02d}_*.png')) if isinstance(key,int) else Path(key)
        p=self.doc.add_paragraph();f=p.paragraph_format;f.space_before=Pt(5);f.space_after=Pt(0);f.keep_with_next=True;f.line_spacing=1.;p.alignment=Align.CENTER
        p.add_run().add_picture(str(path),width=Cm(width))
        if caption:self.para(caption,8.9,NOTE,False,14,2,7,'center')
    def table(self,headers,vals,widths=None,left=(0,),hi=(),size=9.65,rowspace=14.5,vertical=54):
        n=len(headers);w=widths or [1]*n;w=[v*self.width/sum(w) for v in w]
        assert n==len(w) and all(len(r)==n for r in vals)
        table=self.doc.add_table(rows=0,cols=n);table.alignment=TA.CENTER;table.autofit=False
        props=table._tbl.tblPr
        borders=O('w:tblBorders')
        for t in ['top','left','bottom','right','insideH','insideV']:
            b=O('w:'+t);b.set(qn('w:val'),'nil');borders.append(b)
        props.append(borders);mar=O('w:tblCellMar')
        for t,v in [('top',vertical),('bottom',vertical),('left',83),('right',83)]:
            x=O('w:'+t);x.set(qn('w:w'),str(v));x.set(qn('w:type'),'dxa');mar.append(x)
        props.append(mar)
        for j,cell in enumerate(table.columns):cell.width=Cm(w[j])
        for i,values in enumerate([headers]+list(vals)):
            row=table.add_row()
            if i==0:row._tr.get_or_add_trPr().append(O('w:tblHeader'))
            row._tr.get_or_add_trPr().append(O('w:cantSplit'))
            for j,(cell,v) in enumerate(zip(row.cells,values)):
                cell.width=Cm(w[j]);cell.vertical_alignment=VA.CENTER
                p=paragraph(cell.paragraphs[0],rowspace,0,0,'left' if j in left else 'right');trim(p)
                shade=INK if not i else MINT if i-1 in hi else PALE if i%2 else '#FFFFFF'
                set_bg(cell,shade)
                text_style(p.add_run(str(v)),size,('#FFFFFF' if i==0 else TEAL if i-1 in hi else TEXT if j==0 else INK),i==0 or i-1 in hi)
        self.para('',1,INK,False,2,0,1)
    def source(self,n,text,link,title):
        p=self.para(f'{n}.  '+text+'   ',9.05,TEXT,False,15,0,3)
        hyperlink(p,title,link)
    def save(self):
        assert 10<=self.page_no<=15
        path=SLIDES/'北邮多序列实验报告.docx';self.doc.save(path);print(self.page_no,'sections',path)
