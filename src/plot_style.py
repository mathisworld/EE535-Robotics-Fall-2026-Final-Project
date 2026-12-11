"""Prefer the paper typeface; Linux replay also supports freely available serif fonts."""
from matplotlib import font_manager,rcParams

def paper_style():
    available={font.name for font in font_manager.fontManager.ttflist}
    name=next(n for n in ("Times New Roman","Liberation Serif","DejaVu Serif") if n in available)
    rcParams.update({"font.family":name,"pdf.fonttype":42,"ps.fonttype":42})
    return name
