"""Slides and merged vector gallery; list slides explicitly to avoid mixing in unrelated outputs."""
from layout import *
from pptx import Presentation
from pptx.util import Inches
import fitz
def main():
    files=sorted(FIG.glob('[0-9][0-9]_*.png'))
    assert [int(i.name[:2]) for i in files]==list(range(1,29))
    ppt=Presentation();ppt.slide_width=Inches(40/3);ppt.slide_height=Inches(7.5)
    pp=ppt.core_properties;pp.title='北邮课程实验 · 28 张汇报选图';pp.author='智能医学影像技术实验小组';pp.comments=''
    doc=fitz.open();bookmarks=[]
    for idx,path in enumerate(files,1):
        s=ppt.slides.add_slide(ppt.slide_layouts[6]);title=path.stem.replace('_','    ')
        with Image.open(path) as im:assert im.size==(2560,1440)
        img=s.shapes.add_picture(str(path),0,0,ppt.slide_width,ppt.slide_height)
        img.name=title;img._element.nvPicPr.cNvPr.set('descr',title)
        s.notes_slide.notes_text_frame.text=('第 %d 张，%s。'%(idx,path.stem[3:])+'原图保存在 02_汇报主图 文件夹。保留 PNG、PDF 和 SVG。整页图像便于复制到其他演示文稿。')
        with fitz.open(FIG/'矢量版'/(path.stem+'.pdf')) as d:
            assert d.page_count==1;doc.insert_pdf(d)
        bookmarks.append([1,title,idx])
    doc.set_toc(bookmarks);doc.set_metadata(dict(title=pp.title,author=pp.author))
    f=SLIDES/'28张汇报选图.pdf';doc.save(f,garbage=4,deflate=True);doc.close()
    with fitz.open(f) as a:assert len(a)==len(a.get_toc())==28
    path=SLIDES/'28张汇报选图.pptx';ppt.save(path)
    assert len(Presentation(path).slides)==28
    print('Verified',path.name,f.name)
if __name__=='__main__':main()
