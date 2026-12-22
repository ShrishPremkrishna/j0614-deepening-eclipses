"""Minimal reader for the TABLEDATA VOTables APPLAUSE returns (declared as VOTable, no binary)."""
import re
def read(p):
    s = open(p, encoding="utf8", errors="replace").read(); f = re.findall(r'<FIELD name="([^"]+)"', s); return [dict(zip(f, re.findall(r"<TD>([^<]*)</TD>", r))) for r in re.findall(r"<TR>(.*?)</TR>", s, re.S)]
