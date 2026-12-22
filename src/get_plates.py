"""Ask the APPLAUSE archive for the European plates and save the replies in raw/plates. Then: plates_eu.py freeze. Takes about 15 minutes; run again if the server is busy."""
import os, time, urllib.parse, urllib.request; from votab import read
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw", "plates"); os.makedirs(RAW+"/apc", exist_ok=True)
def ask(q, f):
    p = os.path.join(RAW, f)
    for _ in range(5):
        if os.path.exists(p) and b'value="OK"' in open(p, "rb").read(): return
        try: open(p, "wb").write(urllib.request.urlopen("https://www.plate-archive.org/tap/sync", urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", QUERY=q)).encode(), timeout=90).read())
        except OSError as e: print(f, e)
        time.sleep(2)
ask("SELECT * FROM applause_dr4.source_calib WHERE gaiaedr3_id=3325184060186731392", "ap_target.xml"); P = sorted({x["plate_id"] for x in read(RAW+"/ap_target.xml")})
ask("SELECT plate_id, archive_id, exposure_num, jd_start, jd_mid, jd_weighted, jd_end, exptime, flag_time, num_sub, method_code, object_name FROM applause_dr4.exposure WHERE plate_id IN (%s)" % ",".join(P), "ap_exp.xml")
for k in P: ask(f"SELECT plate_id,scan_id,solution_num,natmag,natmag_error,bpmag,sextractor_flags,phot_range_flags,annular_bin,gaiaedr3_id,gaiaedr3_bp_rp,gaiaedr3_gmag,ra_icrs,dec_icrs FROM applause_dr4.source_calib WHERE plate_id={k} AND ra_icrs BETWEEN 92.05 AND 95.05 AND dec_icrs BETWEEN 5.98 AND 8.98 AND gaiaedr3_bp_rp BETWEEN 0 AND 0.9 AND natmag BETWEEN 9 AND 12.6", f"apc/{k}.xml")
