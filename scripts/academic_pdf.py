"""Renderização acadêmica em LaTeX, com alternativa portátil em ReportLab."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.config import DEFAULT_CONFIG,load_config

def tex_escape(text):
    mapping={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#',
             '_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}',
             '±':r'\(\pm\)','×':r'\(\times\)'}
    return ''.join(mapping.get(c,c) for c in str(text))

def make_tex(content,folder):
    course=content['course'];code,_,name=course.partition(' - ')
    e=tex_escape
    parts=[r'''\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[brazil]{babel}
\usepackage[margin=2.2cm]{geometry}
\usepackage{graphicx,booktabs,amsmath,amssymb,xcolor,hyperref,caption,float,listings}
\definecolor{courseblue}{HTML}{193B65}
\hypersetup{colorlinks=true,urlcolor=courseblue,linkcolor=black,
  pdftitle={Classificação da Curvatura Cervical},pdfauthor={Judyson Andrade Justino}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\setlength{\emergencystretch}{2em}
\captionsetup{font=small,labelfont=bf}
\lstset{basicstyle=\ttfamily\small,frame=single,breaklines=true,columns=fullflexible,
  keepspaces=true,showstringspaces=false,xleftmargin=3pt,xrightmargin=3pt}
\pagestyle{plain}
\begin{document}
\begin{titlepage}
\centering
\vspace*{2.65cm}
''',r'{\large\bfseries\color{courseblue} '+e(code)+r'\\[2mm]'+e(name)+r'\par}',
      r'\vspace{1.0cm}',r'{\fontsize{24.8}{30}\selectfont\bfseries '+e(content['title'])+r'\par}',
      r'\vspace{5mm}',r'{\large ResNet18 e realce de contraste CLAHE\par}',
      r'\vspace{1.2cm}',r'\rule{0.72\textwidth}{1pt}\par',r'\vspace{1.1cm}',
      r'{\large\bfseries '+e(content['author'])+r'\par}',r'\vspace{4mm}',
      r'{\normalsize Disciplina: '+e(course)+r'\par}',r'\vfill',
      r'{\large '+e(content['city'])+r'\\'+e(content['date'])+r'\par}',
      r'\end{titlepage}',r'\setcounter{page}{1}']
    refs=False
    for b in content['blocks']:
        kind=b['type']
        if kind=='heading':
            if b['text']=='Referências':
                parts += [r'\begin{thebibliography}{9}'];refs=True;continue
            cmd='subsection' if b.get('level')==2 else 'section*' if b.get('level')==0 else 'section'
            parts += ['\\'+cmd+'{'+e(b['text'])+'}']
        elif kind=='paragraph':parts += [e(b['text'])+'\n']
        elif kind=='equation':parts += [r'\begin{equation}',b['latex'],r'\end{equation}']
        elif kind=='figure':
            source=Path(b['file']);vector=source.with_suffix('.pdf')
            if (folder/vector).exists():source=vector
            parts += [r'\begin{figure}[H]',r'\centering',
                      r'\includegraphics[width=\textwidth,height='+str(b.get('height_cm',8))+r'cm,keepaspectratio]{\detokenize{'+source.as_posix()+r'}}',
                      r'\caption{'+e(b['caption'])+r'}',r'\end{figure}']
        elif kind=='table':
            cols=len(b['rows'][0])
            fractions={2:[.38,.56],4:[.23,.26,.20,.23],5:[.27,.15,.17,.15,.15]}.get(cols,[.88/cols]*cols)
            spec='@{}'+' '.join('p{'+str(round(f,3))+r'\textwidth}' for f in fractions)+'@{}'
            parts += [r'\begin{table}[H]',r'\centering',r'\caption{'+e(b['caption'])+r'}',
                      r'\small\renewcommand{\arraystretch}{1.14}',r'\begin{tabular}{'+spec+r'}',r'\toprule',
                      ' & '.join(r'\textbf{'+e(v)+'}' for v in b['rows'][0])+r' \\',r'\midrule']
            for row in b['rows'][1:]:parts += [' & '.join(e(v) for v in row)+r' \\']
            parts += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
        elif kind=='code':parts += [r'\begin{lstlisting}',b['text'],r'\end{lstlisting}']
        elif kind=='reference':parts += [r'\bibitem{ref'+str(b['number'])+r'} '+e(b['text'])+r'\par\url{'+b['url']+r'}']
    if refs:parts += [r'\end{thebibliography}']
    parts += [r'\end{document}']
    return '\n'.join(parts)

def reportlab_pdf(content,folder,dest):
    """Alternativa com capa e tabelas sóbrias quando não há compilador LaTeX."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER,TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,KeepTogether,PageBreak,Preformatted
    width=A4[0]-124.72
    body=ParagraphStyle('Body',fontName='Times-Roman',fontSize=11,leading=14.5,spaceAfter=7,alignment=TA_JUSTIFY)
    heading=ParagraphStyle('Head',fontName='Times-Bold',fontSize=14,leading=18,spaceBefore=15,spaceAfter=8,keepWithNext=True)
    subheading=ParagraphStyle('Subhead',parent=heading,fontSize=12,leading=16)
    caption=ParagraphStyle('Caption',fontName='Times-Roman',fontSize=9,leading=12,alignment=TA_CENTER,spaceAfter=7)
    cell=ParagraphStyle('Cell',fontName='Times-Roman',fontSize=9,leading=12)
    mono=ParagraphStyle('Mono',fontName='Courier',fontSize=8,leading=11)
    def cover(canvas,doc):
        canvas.setFillColor(colors.HexColor('#193b65'));canvas.setFont('Times-Bold',14)
        code,_,name=content['course'].partition(' - ')
        canvas.drawCentredString(A4[0]/2,689,code);canvas.drawCentredString(A4[0]/2,671,name)
        canvas.setFillColor(colors.black);canvas.setFont('Times-Bold',24)
        canvas.drawCentredString(A4[0]/2,611,content['title'])
        canvas.setFont('Times-Roman',12);canvas.drawCentredString(A4[0]/2,579,'ResNet18 e realce de contraste CLAHE')
        canvas.setLineWidth(1);canvas.line(128.24,523.59,467.04,523.59)
        canvas.setFont('Times-Bold',12);canvas.drawCentredString(A4[0]/2,474,content['author'])
        canvas.setFont('Times-Roman',11);canvas.drawCentredString(A4[0]/2,447,'Disciplina: '+content['course'])
        canvas.setFont('Times-Roman',12);canvas.drawCentredString(A4[0]/2,77,content['city']);canvas.drawCentredString(A4[0]/2,62,content['date'])
    def footer(canvas,doc):
        canvas.setFont('Times-Roman',11);canvas.drawCentredString(A4[0]/2,31,str(doc.page-1))
    story=[Spacer(1,1),PageBreak()];sec=0;sub=0;fig_no=0;table_no=0
    for b in content['blocks']:
        k=b['type']
        if k=='heading':
            if b.get('level')==2:sub+=1;label=f'{sec}.{sub}  '+b['text'];style=subheading
            elif b.get('level')==0:label=b['text'];style=heading
            else:sec+=1;sub=0;label=f'{sec}  '+b['text'];style=heading
            story.append(Paragraph(escape(label),style))
        elif k=='paragraph':story.append(Paragraph(escape(b['text']),body))
        elif k=='equation':story.append(Paragraph(escape(b['text']),caption))
        elif k=='figure':
            fig_no+=1;im=Image(str(folder/b['file']));scale=min(width/im.imageWidth,b.get('height_cm',8)*28.346/im.imageHeight)
            im.drawWidth=im.imageWidth*scale;im.drawHeight=im.imageHeight*scale
            story.append(KeepTogether([Spacer(1,6),im,Paragraph(escape(f'Figura {fig_no}: '+b['caption']),caption)]))
        elif k=='table':
            table_no+=1
            rows=[[Paragraph(('<b>'+escape(str(v))+'</b>') if i==0 else escape(str(v)),cell) for v in row] for i,row in enumerate(b['rows'])]
            t=Table(rows,colWidths=[width/len(rows[0])]*len(rows[0]),repeatRows=1)
            t.setStyle(TableStyle([('LINEABOVE',(0,0),(-1,0),.8,colors.black),('LINEBELOW',(0,0),(-1,0),.5,colors.black),('LINEBELOW',(0,-1),(-1,-1),.8,colors.black),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
            story.append(KeepTogether([Paragraph(escape(f'Tabela {table_no}: '+b['caption']),caption),t,Spacer(1,9)]))
        elif k=='code':story.append(Preformatted(b['text'],mono))
        elif k=='reference':story.append(Paragraph(escape(f'[{b["number"]}] {b["text"]} {b["url"]}'),body))
    pdf=SimpleDocTemplate(str(dest),pagesize=A4,leftMargin=62.36,rightMargin=62.36,topMargin=57,bottomMargin=56,title=content['title'],author=content['author'])
    pdf.build(story,onFirstPage=cover,onLaterPages=footer)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    p.add_argument('--report-dir',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--engine',choices=['auto','tectonic','reportlab'],default='auto')
    p.add_argument('--offline',action='store_true',help='Usa apenas recursos LaTeX já presentes no cache.')
    args=p.parse_args();config=load_config(args.config)
    folder=(args.report_dir or config['paths']['report_dir']).resolve()
    content=json.loads((folder/'report_content.json').read_text(encoding='utf-8'))
    tex=folder/'relatorio.tex';tex.write_text(make_tex(content,folder),encoding='utf-8')
    dest=args.output or folder/'relatorio.pdf'
    executable=shutil.which('tectonic')
    use_tex=args.engine=='tectonic' or (args.engine=='auto' and executable)
    if use_tex:
        if not executable:raise FileNotFoundError('Tectonic não encontrado no PATH.')
        env=os.environ.copy();cache=ROOT/'.cache/tectonic'
        cache.mkdir(parents=True,exist_ok=True);env['TECTONIC_CACHE_DIR']=str(cache)
        cmd=[executable,'--keep-logs','--keep-intermediates','-o',str(folder),str(tex)]
        if args.offline:cmd.insert(1,'--only-cached')
        subprocess.run(cmd,cwd=folder,env=env,check=True)
        generated=folder/'relatorio.pdf'
        if dest.resolve()!=generated.resolve():shutil.copyfile(generated,dest)
    else:reportlab_pdf(content,folder,dest)
    print(f'PDF gerado: {dest}')

if __name__=='__main__':main()
