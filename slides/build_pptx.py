"""Build slides.pptx from the Beamer deck (main.tex).

Every slide is the LaTeX-typeset page rendered at 300 dpi, so the math looks
exactly as in the PDF. The demo GIFs (../demo/<name>.gif) are placed over their
still frames at the positions LaTeX recorded (\\gifimage, zref savepos), so they
animate in PowerPoint, Keynote and Google Slides. Speaker notes (\\spnote) go
into each slide's notes field.

Usage:  python build_pptx.py        (needs xelatex, ghostscript, python-pptx)
Edit main.tex, never the .pptx: text in the .pptx is an image.
"""
import os, re, subprocess, sys, tempfile
from pptx import Presentation
from pptx.util import Emu
from pptx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(HERE, '..', 'demo')
SP = 65536.0          # TeX scaled points per pt


def run(cmd):
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f'failed: {" ".join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')


def notes_from_tex(tex):
    """Contents of every \\spnote{...} in order (brace matched)."""
    out, i = [], 0
    while True:
        i = tex.find('\\spnote{', i)
        if i < 0:
            return out
        j = i + len('\\spnote{'); depth = 1; k = j
        while depth:
            depth += {'{': 1, '}': -1}.get(tex[k], 0); k += 1
        out.append(tex[j:k - 1]); i = k


def plain(s):
    """Light LaTeX-to-text cleanup for the notes field."""
    s = re.sub(r'(?<!\\)%.*', '', s)
    s = s.replace('~', ' ').replace('--', '–').replace('\\%', '%').replace("``", '“').replace("''", '”')
    s = re.sub(r'\\(emph|textbf|textit|texttt|alert)\{([^{}]*)\}', r'\2', s)
    s = re.sub(r'\$([^$]*)\$', r'\1', s)
    s = re.sub(r'\\[a-zA-Z]+\s*', '', s).replace('{', '').replace('}', '')
    return re.sub(r'\s+', ' ', s).strip()


def main():
    for _ in range(2):
        run(['xelatex', '-interaction=nonstopmode', 'main.tex'])
    aux = open(os.path.join(HERE, 'main.aux')).read()
    tex = open(os.path.join(HERE, 'main.tex')).read()

    lab = {m[0]: (int(m[1]) / SP, int(m[2]) / SP, int(m[3])) for m in re.findall(
        r'\\zref@newlabel\{([\w-]+)\}\{\\posx\{(-?\d+)\}\\posy\{(-?\d+)\}\\abspage\{(\d+)\}\}', aux)}
    sizes = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(
        r'\\gifsize\{(\w+)\}\{([\d.]+)pt\}\{([\d.]+)pt\}', aux)}

    # page size in pt
    mb = subprocess.run(['gs', '-q', '-dNODISPLAY', '-dNOSAFER', '-c',
                         '(main.pdf) (r) file runpdfbegin 1 pdfgetpage /MediaBox pget pop == '
                         'pdfpagecount == quit'], cwd=HERE, capture_output=True, text=True).stdout.split('\n')
    x0, y0, PW, PH = map(float, mb[0].strip('[] ').split())
    npages = int(mb[1])

    with tempfile.TemporaryDirectory() as tmp:
        run(['gs', '-q', '-dNOPAUSE', '-dBATCH', '-sDEVICE=png16m', '-r300',
             '-dTextAlphaBits=4', '-dGraphicsAlphaBits=4',
             f'-sOutputFile={tmp}/p%03d.png', 'main.pdf'])
        prs = Presentation()
        # standard 16:9 widescreen (13.333 x 7.5 in); everything scales from pt
        k = 12192000 / PW                      # EMU per PDF pt
        prs.slide_width = Emu(12192000)
        prs.slide_height = Emu(int(round(PH * k)))
        sz = prs.part._element.find(qn('p:sldSz'))
        if 'type' in sz.attrib:                # template says screen4x3: wrong, and Keynote is picky
            del sz.attrib['type']
        blank = prs.slide_layouts[6]
        slides = []
        for p in range(1, npages + 1):
            s = prs.slides.add_slide(blank)
            s.shapes.add_picture(f'{tmp}/p{p:03d}.png', 0, 0, prs.slide_width, prs.slide_height)
            slides.append(s)

        for name, (w, h) in sizes.items():
            x, y, page = lab[f'gif-{name}']
            gif = os.path.join(DEMO, f'{name}.gif')
            top = PH - y - h
            slides[page - 1].shapes.add_picture(
                gif, Emu(int(x * k)), Emu(int(top * k)),
                Emu(int(w * k)), Emu(int(h * k)))
            print(f'gif {name}: page {page}, at ({x:.1f}, {top:.1f}) pt, {w:.1f} x {h:.1f} pt')

        notes = notes_from_tex(tex)
        for k, txt in enumerate(notes, 1):
            page = lab[f'note-{k}'][2]
            slides[page - 1].notes_slide.notes_text_frame.text = plain(txt)
        print(f'{npages} slides, {len(notes)} notes')
        prs.save(os.path.join(HERE, 'slides.pptx'))
    print('wrote slides.pptx')


if __name__ == '__main__':
    main()
