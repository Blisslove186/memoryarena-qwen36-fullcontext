"""Download checksum-verified release wheels in resumable byte ranges from public upstream releases."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,math,os,re,subprocess,uuid,zipfile
from pathlib import Path
from urllib.parse import unquote,urlsplit
from tempfile import NamedTemporaryFile
base=Path('/study/cache/wheels');base.mkdir(parents=True,exist_ok=True)
items=[
('https://github.com/vllm-project/vllm/releases/download/v0.20.0/vllm-0.20.0%2Bcu129-cp38-abi3-manylinux_2_31_x86_64.whl','b687351527b0bca7f6b0f367b6c93499e19b06f0c9a05b01084c043f7ec50ce7'),
('https://download-r2.pytorch.org/whl/cu129/torch-2.11.0%2Bcu129-cp312-cp312-manylinux_2_28_x86_64.whl','68b83cb7d7d43bc67c2833c8aebaea6a966f2017c3389885affa3361c258b7e3'),
('https://download-r2.pytorch.org/whl/cu129/torchvision-0.26.0%2Bcu129-cp312-cp312-manylinux_2_28_x86_64.whl','086aa9ac91e56cf339ea6c646bc000b970e62159b609d84e0a2d3c9859fe5885'),
('https://download-r2.pytorch.org/whl/cu129/torchaudio-2.11.0%2Bcu129-cp312-cp312-manylinux_2_28_x86_64.whl','de4105653562f031edd6ddf7dd1485f07db6ac62cdc90d17364648cd3c89eb5a'),
('https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl','293e9547a655b25499198ab15a525b05b9407a75f10255e405e8c3854329ab63')]
def fetch(url,start,end,out):
    header=out.with_suffix('.headers')
    for attempt in range(5):
        r=subprocess.run(['curl','-fsSL','--connect-timeout','12','--max-time','150','--retry','2','-D',str(header),'-H','Accept-Encoding: identity','--range',f'{start}-{end}','-o',str(out),url+f'?machunk={start}-{end}&try={attempt}'])
        if r.returncode:continue
        matches=re.findall(r'(?im)^content-range:\s*bytes (\d+)-(\d+)/(\d+)',header.read_text(errors='replace'))
        if matches:
            a,b,total=map(int,matches[-1]); real_end=min(end,total-1)
            if a==start and b==real_end and out.stat().st_size==real_end-start+1:return total
    raise IOError(f'failed range {start} of {url.split("/")[-1]}')
def stage(item):
    url,sha=item;dest=base/unquote(urlsplit(url).path.rsplit('/',1)[-1])
    if dest.exists():
        if sha:
            with dest.open('rb') as f:
                digest=hashlib.file_digest(f,'sha256').hexdigest()
            if sha!=digest:raise ValueError(f'cached release checksum mismatch: {dest.name}')
        return
    parts=base/(dest.name+'.ranges');parts.mkdir(exist_ok=True)
    size=fetch(url,0,0,parts/'size');block=4*2**20
    def part(i):
        a=i*block;b=min(a+block,size)-1;p=parts/str(i)
        if p.exists() and p.stat().st_size==b-a+1:return p
        temp=parts/f'{i}.partial'
        assert fetch(url,a,b,temp)==size;temp.replace(p);return p
    with ThreadPoolExecutor(4) as pool: pieces=list(pool.map(part,range(math.ceil(size/block))))
    target=dest.with_suffix('.pending');h=hashlib.sha256()
    with target.open('wb') as f:
        for p in pieces:
            data=p.read_bytes();h.update(data);f.write(data)
    if sha:assert sha==h.hexdigest(),dest
    with zipfile.ZipFile(target) as z:assert z.testzip() is None
    target.replace(dest);print('verified',dest.name,h.hexdigest(),flush=True)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:items=json.loads(Path(sys.argv[1]).read_bytes())
    with ThreadPoolExecutor(3) as pool:list(pool.map(stage,items))
