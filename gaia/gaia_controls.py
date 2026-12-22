"""Gaia-only comparison windows. Query the DR4 catalog, select nearby quiet
stars before seeing any windows, and save the replies in gaia_controls/.
"""
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor
import csv
import math
import re

folder = Path(__file__).resolve().parent/'gaia_controls'
server = 'https://gea.esac.esa.int/'
# Match the brightness range of the unresolved system before and in eclipse.
q = """SELECT source_id,ra,dec,phot_g_mean_mag,bp_rp,ruwe,ipd_frac_multi_peak
FROM gaiadr4.gaia_source WHERE
1=CONTAINS(POINT(ra,dec),CIRCLE(93.55372,7.47814,0.8))
AND phot_g_mean_mag BETWEEN 10.25 AND 11.5
AND ruwe < 1.2 AND ipd_frac_multi_peak=0 AND bp_rp BETWEEN 0.1 AND 1.1"""
def request(name,url,prefix):
    target=folder/name
    if target.exists():return True
    try:
        with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=65) as r:
            body=r.read()
        if not body.startswith(prefix):
            print(name,'unexpected response',len(body),flush=True)
            return False
        with target.open('xb') as f:f.write(body)
        print(name,len(body),flush=True)
        return True
    except HTTPError as e:
        msg=re.search(r'Message: </b>([^<\n]+)',e.read().decode(errors='replace'))
        print(name,e.code,msg.group(1)[:150] if msg else '',flush=True)
    except OSError as e:
        print(name,str(e),flush=True)
    return False

def controls():
    with (folder/'quiet.csv').open() as f:rec=list(csv.DictReader(f))
    def score(r):
        sep=math.hypot((float(r['ra'])-93.55372)*.9915,float(r['dec'])-7.47814)
        return sep+.45*abs(float(r['bp_rp'])-.44)
    return [r for bright in (True,False) for r in sorted(rec,key=score)
            if (float(r['phot_g_mean_mag'])<10.95)==bright]

def fetch(r):
    sid=r['source_id']
    assert sid!='3325184060189802880'
    args=dict(RETRIEVAL_TYPE="EPOCH_IMAGE",ID='Gaia DR4 '+sid,DATA_STRUCTURE='DATAMODEL_STANDARD',
              FORMAT='fits',RELEASE='Gaia DR4')
    return request(sid+'.fits',server+'data-server/data?'+urlencode(args),b'SIMPLE  ')

if __name__=='__main__':
    folder.mkdir(parents=True,exist_ok=True)
    url=server+'tap-server/tap/sync?'+urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q))
    if request('quiet.csv',url,b'source_id'):
        rows=controls()
        indices=[r for bright in (True,False) for r in [s for s in rows if (float(s['phot_g_mean_mag'])<10.95)==bright][:4]]
        print('candidates',len(rows),'selected',len(indices),flush=True)
        with ThreadPoolExecutor(3) as pool:
            print('downloaded',sum(pool.map(fetch,indices)))
