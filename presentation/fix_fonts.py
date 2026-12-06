#!/usr/bin/env python3
"""Post-process the pptxgenjs output (keeps zip order so PowerPoint opens it cleanly).

    python fix_fonts.py HoopVision_EECS442.pptx

* replaces pptxgenjs's hard-coded 'Arial' with the deck font in masters, layouts, slides and charts;
* writes the deck's colour scheme and heading/body fonts (from <deck>.theme.json, saved by
  build_deck.js) into ppt/theme/theme*.xml, so scheme colours resolve to the HoopVision palette.
"""
import json
import os
import re
import shutil
import sys
import zipfile

SLOTS = ["dk1", "lt1", "dk2", "lt2", "accent1", "accent2", "accent3", "accent4",
         "accent5", "accent6", "hlink", "folHlink"]


def apply_theme(xml: str, theme: dict) -> str:
    for slot in SLOTS:
        val = theme["colors"][slot]
        xml = re.sub(rf"<a:{slot}>.*?</a:{slot}>", f'<a:{slot}><a:srgbClr val="{val}"/></a:{slot}>', xml, flags=re.S)
    xml = re.sub(r'(<a:clrScheme name=")[^"]*', lambda m: m.group(1) + theme["name"], xml)
    for tag, face in (("majorFont", theme["headFontFace"]), ("minorFont", theme["bodyFontFace"])):
        xml = re.sub(rf'(<a:{tag}>\s*<a:latin typeface=")[^"]*', lambda m: m.group(1) + face, xml)
    return xml


def main(src: str) -> None:
    theme_path = src + ".theme.json"
    theme = json.load(open(theme_path)) if os.path.exists(theme_path) else None
    tmp = src + ".tmp"
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for it in zi.infolist():
            data = zi.read(it.filename)
            if it.filename.endswith(".xml") and it.filename.startswith(
                    ("ppt/slideMasters", "ppt/slideLayouts", "ppt/slides/", "ppt/charts")):
                data = data.replace(b'typeface="Arial"', b'typeface="Google Sans"')
            if theme and re.fullmatch(r"ppt/theme/theme\d+\.xml", it.filename):
                data = apply_theme(data.decode("utf-8"), theme).encode("utf-8")
            zo.writestr(it, data)
    shutil.move(tmp, src)
    if theme:
        os.remove(theme_path)
    print("post-processed:", src)


if __name__ == "__main__":
    main(sys.argv[1])
