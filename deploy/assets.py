"""Fetch and validate each immutable upstream object; repeated runs reuse validated files."""
import concurrent.futures, hashlib, json, os, subprocess, sys, time
from pathlib import Path
base=Path('/study')
def digest(path, spec):
    algo='sha256' if spec.get('sha256') else 'sha1'
    obj=hashlib.new(algo)
    if algo=='sha1': obj.update(f"blob {path.stat().st_size}\0".encode())
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):obj.update(block)
    return obj.hexdigest()==spec.get('sha256',spec.get('git_oid'))
def get(item):
    group,spec=item; path=base/'assets'/group/spec['member']
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists() and path.stat().st_size==spec['bytes'] and digest(path,spec):return
    part=path.with_suffix(path.suffix+'.part')
    for attempt in range(3):
        extra=['-C','-'] if part.exists() and part.stat().st_size<spec['bytes'] else []
        rc=subprocess.run(['curl','-fsSL','--max-time','1200','--connect-timeout','20','--retry','3',*extra,'-o',str(part),spec['url']]).returncode
        if not rc and part.stat().st_size==spec['bytes'] and digest(part,spec):
            os.replace(part,path);print('OK',group,spec['member'],spec['bytes'],flush=True);return
        if part.exists() and (rc==33 or part.stat().st_size>=spec['bytes']):part.unlink()
    raise RuntimeError(f"{group}/{spec['member']}")
# The offline BM25 experiment needs the independently verified 221 references
# in search-runtime/references.jsonl. Dense index/auxiliary resources may be
# archived locally, but are intentionally outside the runtime prerequisites.
required={'tasks','shop','travel','search-corpus','search-queries','formal'}
groups=sorted(p for p in (base/'deploy/assets').glob('*.json') if p.stem in required)
items=[(g.stem,s) for g in groups for s in json.loads(g.read_bytes())['items']]
# Task manifests, travel, and index first to unblock CPU integration.
items.sort(key=lambda v:(v[0] not in ('tasks','travel','search-index'),v[1]['bytes']))
fail=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    work={pool.submit(get,i):i for i in items}
    for event in concurrent.futures.as_completed(work):
        try:event.result()
        except Exception as e:fail.append(str(e));print('FAILED',str(e),flush=True)
if fail:sys.exit(1)
(base/'assets/.verified').write_text(str(len(items))+' validated upstream objects\n')
