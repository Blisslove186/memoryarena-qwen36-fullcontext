"""Launch on explicitly named, rechecked idle devices. Does not queue or preempt."""
import argparse,datetime,hashlib,json,os,re,signal,socket,subprocess,sys,time
from contextlib import ExitStack
from pathlib import Path
from inventory import inventory_snapshot
from check_weights import SPEC, check as check_weights


def directory(variable):
    value = os.getenv(variable)
    if not value:
        raise RuntimeError(f"Set {variable} to the prepared directory")
    return Path(value).expanduser().resolve(strict=True)


def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));return sock.getsockname()[1]


class ResourcesBusy(RuntimeError):
    """A pre-start reservation conflict. The handoff may recheck later."""


def lock_now(file):
    import fcntl
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ResourcesBusy(f"Reservation already held: {file.name}") from exc


def select(indices, ignore_container_id=None):
    snap=inventory_snapshot(details=False, ignore_container_id=ignore_container_id)
    if snap['warnings'] or snap['allocation']['status'] not in ('absent','inactive'):
        raise RuntimeError('group scheduler or inventory prevents ad-hoc use')
    by_index={int(g['index']):g for g in snap['gpus']}
    out=[by_index[i] for i in indices]
    for g in out:
        bound = any(note in g['reason'] for note in ('已有容器可见此卡', 'GPU 设备已映射到容器'))
        if g.get('state') == 'unknown':
            raise RuntimeError(f"Cannot verify card {g['index']}")
        if bound or not g['idle'] or g['compute_processes'] or g['memory_used']>64:
            raise ResourcesBusy(f"card {g['index']} unavailable")
    return out
def embedding_url(value):
    from urllib.parse import urlsplit
    parts = urlsplit(value)
    if (parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost", "::1")
            or parts.username is not None or parts.password is not None or parts.query or parts.fragment
            or parts.path != "/v1/embeddings" or parts.port is None):
        raise argparse.ArgumentTypeError("use a loopback URL including the port and /v1/embeddings")
    return value


def arguments(argv=None):
    def indices(value):
        if not re.fullmatch(r'[0-9]+(?:,[0-9]+)*', value):
            raise argparse.ArgumentTypeError('expected comma-separated nonnegative physical GPU IDs')
        return [int(index) for index in value.split(',')]

    p=argparse.ArgumentParser()
    p.add_argument('indices',type=indices,help='comma-separated physical actor GPU IDs, e.g. 0,3')
    p.add_argument('--reference-tp4',action='store_true')
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--embedding-gpu', type=int, help='one explicitly approved GPU using the legacy result directory')
    source.add_argument('--embedding-gpus', type=indices, help='one or two additional GPUs for one local embedding service, with separate TP1/TP2 outputs')
    source.add_argument('--embedding-url', type=embedding_url, help='an existing authorized loopback service')
    a=p.parse_args(argv)
    a.tp = 4 if a.reference_tp4 else 2
    if len(a.indices) != a.tp:
        p.error('actor card count must match TP')
    if a.embedding_gpus is not None and (len(a.embedding_gpus) not in (1, 2) or a.reference_tp4):
        p.error('--embedding-gpus requires two actor cards and one or two embedding cards')
    if a.embedding_gpu is not None:
        a.embedding_gpus = [a.embedding_gpu]
    a.embedding_gpus = a.embedding_gpus or []
    selected = a.indices + a.embedding_gpus
    if len(set(selected)) != len(selected) or min(selected) < 0:
        p.error('actor and embedding cards must all be distinct and nonnegative')
    return a


def main():
    a = arguments()
    root = directory('STUDY_ROOT')
    model = directory('MODEL_DIR')
    configured = os.getenv('GPU_LOCK_DIR')
    lock_root = Path(configured) if configured else Path(os.getenv('XDG_RUNTIME_DIR') or '/tmp') / f'memoryarena-gpu-locks-{os.getuid()}'
    if configured:
        lock_root = lock_root.resolve(strict=True)  # Use the site's pre-established cooperative lock directory.
    else:
        lock_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.umask(0o077)
    run_lock = (root / '.study.lock').open('a')
    try:
        lock_now(run_lock)
        prepared_launch(root, model, lock_root, a.indices, a.tp, a.reference_tp4, a.embedding_gpus, a.embedding_url,
                        legacy_single_gpu=a.embedding_gpu is not None)
    finally:
        run_lock.close()


def require_same_devices(selected, expected):
    if expected is not None and selected != expected:
        raise RuntimeError('Physical GPU UUIDs differ from the approved mapping; check the handoff')


def prepared_launch(root, model, lock_root, ids, tp, reference_tp4, embedding_gpus, provided_url, *, legacy_single_gpu=False):
    for key in ('protocol/manifest.json','envs/actor/.verified','protocol/cpu-ready.json'):
        if not (root/key).is_file():raise RuntimeError(f'missing preparation receipt {key}')
    for source in ('launch.py', 'inventory.py', 'check_weights.py', 'model-files.json'):
        local = Path(__file__).resolve().with_name(source)
        if local.read_bytes() != (root / 'deploy' / source).read_bytes():
            raise RuntimeError('Checkout differs from staged preparation. Invoke the staged deploy/launch.py or use a fresh study directory.')
    readiness=json.loads((root/'protocol/cpu-ready.json').read_text())
    if readiness.get('protocol') != 'mage-full-context-reference-v5' or not (root/'.public-study-mage-full-context-v3').is_file():
        raise RuntimeError('Missing v3 five-domain CPU verification; prepare a fresh study directory')
    if len(embedding_gpus) == 1 and not legacy_single_gpu:
        qualified = readiness.get('local_embedding_tp1', {})
        if (qualified.get('tensor_parallel_size') != 1 or qualified.get('runner') != 'pooling'
                or 'logs/embedding-config-tp1-probe.json' not in readiness['files']):
            raise RuntimeError('Missing the single-GPU embedding CPU verification for the three-card profile')
    for rel, digest in readiness['files'].items():
        with (root / rel).open('rb') as source:
            h = hashlib.sha256()
            for block in iter(lambda: source.read(8 * 1024**2), b''):
                h.update(block)
        if h.hexdigest() != digest:
            raise RuntimeError(f'preparation inputs changed: {rel}')
    record = json.loads((root / 'protocol/model-verified.json').read_bytes())
    spec = json.loads(SPEC.read_bytes())
    if record['revision'] != spec['revision']:
        raise RuntimeError('unverified weights')
    check_weights(model, spec, record['files'])
    os.umask(0o077)
    deployment = json.loads((root / 'protocol/deployment.json').read_bytes())
    image = deployment['image_id']
    if docker('image', 'inspect', '--format', '{{.Id}}', image) != image:
        raise RuntimeError('The prepared Docker image is unavailable')
    with ExitStack() as stack:
        selected_ids = ids + embedding_gpus
        cards=select(selected_ids);uuids=[g['uuid'] for g in cards]
        handoff = os.environ.get('MEMORYARENA_EXPECTED_GPU_UUIDS')
        expected = handoff.split(',') if handoff is not None else None
        require_same_devices(uuids, expected)
        for uid in sorted(uuids):
            f=stack.enter_context((lock_root/uid).open('a'))
            lock_now(f)
        time.sleep(3)
        require_same_devices([g['uuid'] for g in select(selected_ids)], uuids)
        now=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        from urllib.parse import urlsplit
        from formal_sandbox import broker
        broker_socket = stack.enter_context(broker(root, image))
        taken = {urlsplit(provided_url).port} if provided_url else set()
        def next_port():
            while True:
                candidate = port()
                if candidate not in taken:
                    taken.add(candidate)
                    return candidate
        model_port, shop_port = next_port(), next_port()
        embed_port = None if provided_url else next_port()
        embed_url = provided_url or f"http://127.0.0.1:{embed_port}/v1/embeddings"
        managed_profile = bool(embedding_gpus) and not legacy_single_gpu
        ref = f'-embedtp{len(embedding_gpus)}' if managed_profile else ('-tp4' if reference_tp4 else '')
        profile = 'mage-full-context-reference-v5' + ref
        output = '/study/runs/' + profile
        hardware = dict(image=image, actor_cards=cards[:tp], tp=tp, model_port=model_port, shop_port=shop_port,
                        embedding_cards=cards[tp:], embedding_url=embed_url, embedding_tp=len(embedding_gpus) or None,
                        protocol_profile=profile, output=output)
        name=f'memoryarena-mage-v3-{os.getuid()}'+ref
        cmd=['create','--name',name,'--network','host','--shm-size','16g','--user',f'{os.getuid()}:{os.getgid()}','--cap-drop','ALL','--security-opt','no-new-privileges','--gpus','"device='+','.join(uuids)+'"','-v',f'{root}:/study','-v',f'{root}/repos/MemoryArena:/workspace/MemoryArena:ro','-v',f'{root}/repos/MAGE:/workspace/MAGE:ro','-v',f'{model}:/model:ro','--workdir','/workspace/MAGE']
        env = dict(TP=tp, MODEL_PORT=model_port, SHOP_PORT=shop_port, LAUNCH_ID=now,
                   EXPERIMENT_OUTPUT=output,
                   MEMORYARENA_SERVICE_RECEIPT='/study/protocol/service-'+profile+'.json',
                   MAGE_SEARCH_LIVE_RECEIPT='/study/protocol/mage-search-live'+ref+'.json',
                   MAGE_CODE_SOCKET='/study/'+str(broker_socket.relative_to(root)),
                   ACTOR_GPU_UUIDS=','.join(uuids[:tp]), VLLM_EMBEDDING_URL=embed_url,
                   MAGE_EMBEDDING_SOURCE='provided-local' if provided_url else 'managed',
                   NVIDIA_VISIBLE_DEVICES=','.join(uuids), USER='runner', LOGNAME='runner')
        if embedding_gpus:
            env.update(EMBED_GPU_UUIDS=','.join(uuids[tp:]), EMBED_TP=len(embedding_gpus), EMBED_PORT=embed_port)
        if managed_profile:
            env['MAGE_MANAGED_EMBED_PROFILE'] = profile
        for k,v in env.items():cmd+=['-e',f'{k}={v}']
        label=f'org.memoryarena.fullcontext.launch={now}'
        commands = cmd + ['--label', label, '--entrypoint', 'bash', image, '/study/deploy/run-inside.sh']
        def check_before_start(cid):
            # inventory includes created containers. Ignore exactly the immutable
            # ID of this not-yet-started container and account for every other one.
            require_same_devices([g['uuid'] for g in select(selected_ids, ignore_container_id=cid)], uuids)
            # The handoff treats this receipt as a launch commitment. A busy
            # device discovered while docker create was in progress may be retried.
            with (root/'logs'/f'{now}-hardware.json').open('x') as log:
                json.dump(hardware,log,indent=2)
        supervise(commands, label, uuids, before_start=check_before_start)


def docker(*args, timeout=20):
    env = os.environ.copy()
    for key in ('DOCKER_CONTEXT', 'DOCKER_HOST', 'DOCKER_TLS_VERIFY', 'DOCKER_CERT_PATH', 'DOCKER_API_VERSION'):
        env.pop(key, None)
    command = ['docker', '--host', 'unix:///var/run/docker.sock', *args]
    result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'Docker {args[0]} failed: {result.stderr.strip()}')
    return result.stdout.strip()


def state(cid):
    return json.loads(docker('inspect', '--format', '{{json .State}}', cid))


def foreign_compute(cid, uuids):
    procs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True, timeout=8)
    used = set()
    for line in procs.splitlines():
        gpu, pid = (x.strip() for x in line.split(',', 1))
        if gpu in uuids:
            used.add(pid)
    owned = docker('top', cid, '-eo', 'pid').splitlines()[1:]
    return used - {pid.strip() for pid in owned}


def cleanup_owned(label, cid, may_be_running):
    """Hold the caller's locks until Docker confirms that the owned job is gone."""
    delay = 1
    while True:
        try:
            ids = docker('ps', '-aq', '--no-trunc', '--filter', f'label={label}', '--format', '{{.ID}}').splitlines()
            if not ids:
                return
            if cid:
                ids = [target for target in ids if target == cid]
                if not ids:
                    return
            if len(ids) != 1 or not re.fullmatch('[a-f0-9]{64}', ids[0]):
                raise RuntimeError('Unexpected identity for this launch label; manual inspection required')
            target = ids[0]
            if state(target)['Running']:
                docker('stop', '--time', '10', target, timeout=20)
            docker('rm', target)
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            if not may_be_running:
                # docker create cannot start the workload. A stopped object can be retrieved by label.
                print(f'No start was requested. Inspect the stopped container with label {label}: {exc}', file=sys.stderr, flush=True)
                return
            print(f'Waiting for local Docker to confirm cleanup for {label}; keeping locks: {exc}', file=sys.stderr, flush=True)
            time.sleep(delay)
            delay = min(10, delay * 2)


def supervise(create_command, label, uuids, poll_seconds=8, before_start=None):
    """Create before start so every possibly running process has a known immutable ID."""
    cid = None
    may_be_running = False
    received = []

    def on_signal(signum, _frame):
        received.append(signum)

    def check_signal():
        if received:
            raise SystemExit(128 + received[0])

    with ExitStack() as handlers:
        for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGHUP', None)):
            if sig is not None:
                previous = signal.signal(sig, on_signal)
                handlers.callback(signal.signal, sig, previous)
        try:
            created = docker(*create_command, timeout=120)
            if not re.fullmatch('[a-f0-9]{64}', created):
                raise RuntimeError('Docker create did not return a full container ID')
            cid = created
            check_signal()
            if before_start is not None:
                before_start(cid)  # Docker create is CPU-only; recheck before any GPU workload starts.
                check_signal()
            may_be_running = True  # A transport error after start was sent can hide a successful start.
            docker('start', cid, timeout=120)
            while True:
                check_signal()
                current = state(cid)
                if not current['Running']:
                    if current['Status'] != 'exited' or current['ExitCode']:
                        raise RuntimeError(f'Container exited with state {current}')
                    return
                try:
                    other = foreign_compute(cid, uuids)
                    if other:
                        time.sleep(min(2, poll_seconds))
                        if other & foreign_compute(cid, uuids):
                            raise RuntimeError('Another process is using a selected GPU')
                except (OSError, subprocess.SubprocessError, RuntimeError):
                    if state(cid)['Running']:
                        raise
                    continue  # The workload can exit between inspect and docker top.
                time.sleep(poll_seconds)
        finally:
            cleanup_owned(label, cid, may_be_running)


if __name__ == '__main__':
    try:
        main()
    except ResourcesBusy as exc:
        print(exc, file=sys.stderr)
        sys.exit(75)
