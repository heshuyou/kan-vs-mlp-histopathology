"""Rasterise the exported PDFs at 200 dpi for visual inspection (QA only)."""

import glob
import os
import sys

import pymupdf

OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(OUT, "preview"), exist_ok=True)
for pdf in sorted(glob.glob(os.path.join(OUT, "fig*.pdf"))):
    doc = pymupdf.open(pdf)
    page = doc[0]
    pix = page.get_pixmap(dpi=200)
    dst = os.path.join(OUT, "preview", os.path.basename(pdf).replace(".pdf", ".png"))
    pix.save(dst)
    print("%-28s %5.1f x %5.1f mm  -> %s" % (
        os.path.basename(pdf), page.rect.width * 25.4 / 72, page.rect.height * 25.4 / 72,
        os.path.basename(dst)))
    doc.close()
