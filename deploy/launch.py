"""Launch on explicitly named, rechecked idle devices. Does not queue or preempt."""
import argparse,datetime,hashlib,json,os,re,signal,socket,subprocess,sys,time
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple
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


class InventoryUnavailable(RuntimeError):
    """No startup request was sent and current allocation cannot be verified."""


def lock_now(file):
    import fcntl
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ResourcesBusy(f"Reservation already held: {file.name}") from exc


def select(indices, ignore_container_id=None):
    snap=inventory_snapshot(details=False, ignore_container_id=ignore_container_id)
    if snap['allocation']['status'] == 'active':
        raise RuntimeError('group scheduler prevents ad-hoc use')
    if snap['warnings'] or snap['allocation']['status'] not in ('absent','inactive'):
        raise InventoryUnavailable('GPU inventory or scheduler state is not verifiable: ' + '; '.join(snap['warnings']))
    by_index={int(g['index']):g for g in snap['gpus']}
    out=[by_index[i] for i in indices]
    for g in out:
        bound = any(note in g['reason'] for note in ('已有容器可见此卡', 'GPU 设备已映射到容器'))
        if g.get('state') == 'unknown':
            raise InventoryUnavailable(f"Cannot verify card {g['index']}")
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
    launch_locked(a, root, model, lock_root)


def launch_locked(a, root, model, lock_root, *, expected=None, proof=None, target=None):
    os.umask(0o077)
    with (root / '.study.lock').open('a') as run_lock:
        lock_now(run_lock)
        prepared_launch(root, model, lock_root, a.indices, a.tp, a.reference_tp4, a.embedding_gpus, a.embedding_url,
                        legacy_single_gpu=a.embedding_gpu is not None, expected=expected, proof=proof, target=target)


def require_same_devices(selected, expected):
    if expected is not None and selected != expected:
        raise RuntimeError('Physical GPU UUIDs differ from the approved mapping; check the handoff')


class _Verification(NamedTuple):
    ticket: object
    target: tuple
    cpu_sha256: str
    stamps: tuple


# One private, immutable verification per watcher. No cache file, environment
# variable or serialized ticket can authorize reuse by a different process.
_verified = None


def _handoff_paths(config):
    root, model, locks = (directory(name) for name in ('STUDY_ROOT', 'MODEL_DIR', 'GPU_LOCK_DIR'))
    if root != Path(config['study']).resolve(strict=True) or locks != Path(config['lock_directory']).resolve(strict=True):
        raise RuntimeError('Handoff directory differs from the armed study or cooperative locks')
    ids = list(map(str, config['indices']))
    args = arguments([','.join(ids[:2]), '--embedding-gpus', ','.join(ids[2:])])
    if len(config['gpu_uuids']) != len(ids):
        raise RuntimeError('Handoff GPU identity count mismatch')
    target = (root, model, locks, json.dumps(config, sort_keys=True, separators=(',', ':')))
    return root, model, locks, args, target


def preverify_for_handoff(config):
    """Validate the prepared files while the predecessor runs, without reserving devices."""
    global _verified
    _verified = None
    root, model, _, args, target = _handoff_paths(config)
    cpu_sha, stamps, _ = verify_inputs(root, model, len(args.embedding_gpus) == 1)
    _verified = _Verification(object(), target, cpu_sha, stamps)
    return _verified.ticket


def launch_handoff(config, proof):
    """Only pre-start contention or incomplete resource telemetry allows a retry."""
    root, model, locks, args, target = _handoff_paths(config)
    try:
        launch_locked(args, root, model, locks, expected=list(config['gpu_uuids']), proof=proof, target=target)
    except (ResourcesBusy, InventoryUnavailable) as exc:
        print(exc, file=sys.stderr, flush=True)
        return 75
    return 0


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _file_identity(path):
    # CPython on Windows can report birth time in Path.stat().st_ctime
    # but change time in fstat(). Use the descriptor clock consistently.
    if os.name == 'nt':
        with path.open('rb') as source:
            return _identity(os.fstat(source.fileno()))
    return _identity(path.stat())


def _stamps(paths):
    return tuple((path, path.resolve(strict=True), _file_identity(path)) for path in paths)


def _require_unchanged(stamps):
    if _stamps(row[0] for row in stamps) != stamps:
        raise RuntimeError('A verified file changed during validation or before Docker start')


def _verify_hashes(root, files, stamps):
    identity = {path: stat for path, _, stat in stamps}
    for rel, digest in files.items():
        path = root / rel
        with path.open('rb') as source:
            opened = _identity(os.fstat(source.fileno()))
            if opened != identity[path]:
                raise RuntimeError(f'preparation input changed before hashing: {rel}')
            h = hashlib.sha256()
            for block in iter(lambda: source.read(8 * 1024**2), b''):
                h.update(block)
            if _identity(os.fstat(source.fileno())) != opened or h.hexdigest() != digest:
                raise RuntimeError(f'preparation inputs changed: {rel}')


def verify_inputs(root, model, require_tp1, *, proof=None, target=None):
    controls = [root / key for key in (
        'protocol/cpu-ready.json', 'protocol/model-verified.json', 'protocol/manifest.json',
        'protocol/deployment.json', 'envs/actor/.verified', '.public-study-mage-full-context-v3'
    )]
    for key in ('protocol/manifest.json','envs/actor/.verified','protocol/cpu-ready.json'):
        if not (root/key).is_file():raise RuntimeError(f'missing preparation receipt {key}')
    for source in ('launch.py', 'inventory.py', 'check_weights.py', 'model-files.json'):
        controls.extend((Path(__file__).resolve().with_name(source), root / 'deploy' / source))
    control_stamps = _stamps(dict.fromkeys(controls))
    for source in ('launch.py', 'inventory.py', 'check_weights.py', 'model-files.json'):
        local = Path(__file__).resolve().with_name(source)
        if local.read_bytes() != (root / 'deploy' / source).read_bytes():
            raise RuntimeError('Checkout differs from staged preparation. Invoke the staged deploy/launch.py or use a fresh study directory.')
    cpu_raw = (root/'protocol/cpu-ready.json').read_bytes()
    cpu_sha = hashlib.sha256(cpu_raw).hexdigest()
    readiness = json.loads(cpu_raw)
    if readiness.get('protocol') != 'mage-full-context-reference-v5' or not (root/'.public-study-mage-full-context-v3').is_file():
        raise RuntimeError('Missing v3 five-domain CPU verification; prepare a fresh study directory')
    if require_tp1:
        qualified = readiness.get('local_embedding_tp1', {})
        if (qualified.get('tensor_parallel_size') != 1 or qualified.get('runner') != 'pooling'
                or 'logs/embedding-config-tp1-probe.json' not in readiness['files']):
            raise RuntimeError('Missing the single-GPU embedding CPU verification for the three-card profile')
    record = json.loads((root / 'protocol/model-verified.json').read_bytes())
    spec = json.loads(SPEC.read_bytes())
    if record['revision'] != spec['revision']:
        raise RuntimeError('unverified weights')
    inputs = [root / rel for rel in readiness['files']]
    inputs.extend(model / rel for rel in record['files'])
    stamps = control_stamps + _stamps(dict.fromkeys(inputs))
    check_weights(model, spec, record['files'])
    issued = _verified
    authorized = issued is not None and proof is issued.ticket and issued.target == target
    if authorized and issued.cpu_sha256 != cpu_sha:
        raise RuntimeError('CPU readiness changed after handoff preverification; verify and rearm')
    reuse = authorized and issued.stamps == stamps
    if not reuse:
        _verify_hashes(root, readiness['files'], stamps)
        if authorized:
            # The model's ordinary receipt stores only size and mtime. A
            # replacement can preserve both, but it cannot inherit this inode
            # and ctime. Recheck the pinned object hashes in that case.
            previous = {path: (resolved, identity) for path, resolved, identity in issued.stamps}
            weights = {model / rel for rel in record['files']}
            if any(previous.get(path) != (resolved, identity)
                   for path, resolved, identity in stamps if path in weights):
                check_weights(model, spec)
    _require_unchanged(stamps)
    return cpu_sha, stamps, reuse


def prepared_launch(root, model, lock_root, ids, tp, reference_tp4, embedding_gpus, provided_url, *,
                    legacy_single_gpu=False, expected=None, proof=None, target=None):
    cpu_sha, stamps, reuse = verify_inputs(root, model, len(embedding_gpus) == 1 and not legacy_single_gpu,
                                           proof=proof, target=target)
    os.umask(0o077)
    deployment = json.loads((root / 'protocol/deployment.json').read_bytes())
    image = deployment['image_id']
    if docker('image', 'inspect', '--format', '{{.Id}}', image) != image:
        raise RuntimeError('The prepared Docker image is unavailable')
    with ExitStack() as stack:
        selected_ids = ids + embedding_gpus
        cards=select(selected_ids);uuids=[g['uuid'] for g in cards]
        handoff = os.environ.get('MEMORYARENA_EXPECTED_GPU_UUIDS')
        if expected is None and handoff is not None:
            expected = handoff.split(',')
        require_same_devices(uuids, expected)
        for uid in sorted(uuids):
            f=stack.enter_context((lock_root/uid).open('a'))
            lock_now(f)
        time.sleep(0.2 if reuse else 3)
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
                        protocol_profile=profile, output=output, cpu_readiness_sha256=cpu_sha,
                        reused_preverification=reuse)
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
            _require_unchanged(stamps)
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
