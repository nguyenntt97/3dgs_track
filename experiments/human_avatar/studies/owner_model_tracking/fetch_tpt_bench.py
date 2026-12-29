"""Download TPT-Bench sequence 0015 (rosbags.zip, 11 GB, CC BY 4.0) from Zenodo. Resumable: run it again to continue.

Usage: python3 fetch_tpt_bench.py <output folder>
"""
import os,sys,subprocess,hashlib,time
from concurrent.futures import ThreadPoolExecutor
U="https://zenodo.org/api/records/17718188/files/rosbags.zip/content"; S=11054121078; C=64<<20; MD="50c17ba7fdb96467123af32575d0eb5d"
N=(S+C-1)//C
d=sys.argv[1]; P=d+'/chunks'; os.makedirs(P,exist_ok=True)
if os.path.exists(d+'/rosbags.zip') and os.path.getsize(d+'/rosbags.zip')==S: sys.exit('already complete')
def one(i):
    a=i*C; b=min(S,a+C)-1; f=f'{P}/{i:04d}'; n=b-a+1
    for t in range(30):
        if os.path.exists(f) and os.path.getsize(f)==n: return True
        r=subprocess.run(['curl','-fsSL','-m','600','-r',f'{a}-{b}','-o',f+'.tmp',U])
        if r.returncode==0 and os.path.getsize(f+'.tmp')==n: os.replace(f+'.tmp',f); print(time.strftime('%H:%M:%S'),f'chunk {i} done, {sum(not x.endswith(".tmp") for x in os.listdir(P))}/{N}',flush=True); return True
        time.sleep(min(60,5*(t+1)))
    return False
with ThreadPoolExecutor(6) as e: ok=list(e.map(one,range(N)))
if not all(ok): sys.exit(f'missing chunks {[i for i,o in enumerate(ok) if not o]}')
h=hashlib.md5(); o=d+'/rosbags.zip.new'
with open(o,'wb') as w:
    for i in range(N):
        b=open(f'{P}/{i:04d}','rb').read(); h.update(b); w.write(b)
print('md5',h.hexdigest(),'match',h.hexdigest()==MD)
if h.hexdigest()!=MD: sys.exit(1)
os.replace(o,d+'/rosbags.zip')
for i in range(N): os.remove(f'{P}/{i:04d}')
os.rmdir(P)
subprocess.run(['unzip','-l',d+'/rosbags.zip'])
