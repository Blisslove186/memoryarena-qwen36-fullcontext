"""Freeze the validated CPU deployment and selected Shopping service for launch."""
import hashlib
import json
import re
from pathlib import Path


BASE = Path('/study')
INPUTS = [
    'protocol/deployment.json', 'protocol/model-verified.json', 'deploy/check_weights.py', 'deploy/model-files.json',
    'protocol/manifest.json', 'protocol/mage-search-cpu.json', 'protocol/formal-sandbox-cpu.json',
    'protocol/travel-live-control.json', 'protocol/mage-webshop-control.json',
    'logs/protocol-tests.txt', 'logs/final-worker-tests.txt', 'envs/actor/.verified',
    'logs/vllm-cli-schema.json', 'logs/vllm-freeze.txt', 'logs/bench-freeze.txt',
    'logs/worker-freeze.txt', 'logs/dependency-alignment.json', 'logs/model-config-probe.txt',
    'assets/.verified', 'repos/MemoryArena/.ready', 'repos/MAGE/.ready',
    'deploy/launch.py', 'deploy/inventory.py', 'deploy/runtime.sh', 'deploy/run-inside.sh',
    'deploy/actor-probe.py', 'deploy/finish_prep.py',
    'assets/mage-webshop-reference.py',
    'assets/mage-webshop-v2/build.json', 'deploy/mage_webshop_server.py', 'deploy/mage_webshop_probe.py',
    'deploy/build_mage_webshop.py', 'deploy/fetch_mage_webshop_reference.py', 'deploy/assets/shop.json',
    'deploy/assets/mage-travel.json', 'deploy/assets/mage-search-index.json', 'deploy/assets/mage-embedding.json',
    'deploy/formal_sandbox.py', 'deploy/check_formal_sandbox.py', 'deploy/mage_search_probe.py',
    'deploy/search-python.sh', 'deploy/travel_probe.py', 'deploy/worker-env.sh', 'deploy/prepare-inside.sh',
    'deploy/assets.py', 'deploy/prepare.sh', 'deploy/worker-python.sh',
    'deploy/assets/mage-jdk.json', 'logs/mage-jdk21-modules.txt',
    'deploy/check_embedding_config.py', 'logs/embedding-config-probe.json', 'logs/embedding-config-tp1-probe.json',
    'deploy/handoff_appworld.py', 'deploy/handoff_collection.py',
    'envs/mage-jdk21/bin/java', 'envs/mage-jdk21/lib/modules',
    'envs/mage-jdk21/lib/server/libjvm.so', 'envs/mage-jdk21/release',
    'logs/shop-legacy-freeze.txt', 'deploy/shop-legacy-python.sh',
]


def record(path):
    return json.loads((BASE / path).read_bytes())


def verified(condition, message):
    if not condition:
        raise RuntimeError(message)


def file_digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    checks = INPUTS.copy()
    checks.extend(str(path.relative_to(BASE)) for path in sorted((BASE / 'code/full_context').rglob('*.py')))
    checks.extend(str(path.relative_to(BASE)) for path in sorted((BASE / 'code/tests').glob('test_*.py')))
    for group in ('mage-search-index', 'mage-embedding', 'mage-travel', 'mage-jdk'):
        spec = record('deploy/assets/' + group + '.json')
        for asset in spec['items']:
            rel = 'assets/' + group + '/' + asset['member']
            verified((BASE/rel).stat().st_size == asset['bytes'], 'truncated v3 asset: ' + rel)
            checks.append(rel)
    verified('code/full_context/runner.py' in checks, 'missing benchmark worker code')
    shop_worker = '/study/envs/bench/bin/python'
    service = '/study/deploy/shop-legacy-python.sh'
    build = record('assets/mage-webshop-v2/build.json')
    verified(build['inputs']['mage_revision'] == '868e36bd3bdb378250f2f7457af5960193c9598c'
             and build['inputs']['product_revision'] == 'ce990fff5aee388db2706f07820c578ab68e0453'
             and build['documents'] > 1000000, 'incorrect MAGE WebShop full-catalog build')
    for rel, expected in {**build['inputs']['source_sha256'], **build['index_sha256']}.items():
        key = 'assets/mage-webshop-v2/' + rel
        verified(file_digest(BASE / key) == expected, 'WebShop runtime artifact changed: ' + rel)
        checks.append(key)
    verified(file_digest(BASE / 'assets/mage-webshop-reference.py') ==
             '15fe22a3991908182fb1b3cd7937fcf39448cbaa24a5422c567fc6ee140d610a',
             'unexpected MAGE owner reference')
    for path in checks:
        verified((BASE / path).is_file(), 'missing verified control ' + path)
    lifecycle_path = 'protocol/launcher-lifecycle-probe.json'
    if (BASE / lifecycle_path).is_file():
        lifecycle = record(lifecycle_path)
        launcher_hash = hashlib.sha256((BASE / 'deploy/launch.py').read_bytes()).hexdigest()
        verified(lifecycle['launcher_sha256'] == launcher_hash and lifecycle['gpu_attached'] is False,
                 'GPU supervisor preflight does not match the chosen launcher')
        expected = {'normal', 'monitor_timeout', 'ssh_hangup', 'start_reply_lost'}
        verified(set(lifecycle['cases']) == expected and all(item['owner_container_removed'] for item in lifecycle['cases'].values()),
                 'incomplete container cleanup preflight')
        checks.append(lifecycle_path)
    live = record('logs/dependency-alignment.json')['runtimes']
    verified(live and all(item.get('distributions') and not item.get('error') for item in live.values()), 'dependency inspection failed')
    expected_python = '3.8.13'
    verified(live['shopping_service']['python'] == expected_python, 'audit must inspect the selected Shopping service')
    blocks = re.split(r'^=== (test_\w+) ===$', (BASE / 'logs/final-worker-tests.txt').read_text(), flags=re.M)
    tests = dict(zip(blocks[1::2], blocks[2::2]))
    required = {'test_protocol', 'test_reasoning_search', 'test_gpu_supervisor', 'test_shopping_travel',
                'test_search_comparison', 'test_shopping_reference', 'test_webshop_protocol',
                'test_mage_backend_parity', 'test_search_mage', 'test_mage_travel_reasoning', 'test_formal_sandbox',
                'test_model_actions', 'test_retry_policy', 'test_webshop_exposure',
                'test_four_gpu_launch', 'test_handoff'}
    verified(required <= set(tests) and set(tests) == {p.stem for p in (BASE/'code/tests').glob('test_*.py')}
             and all(re.search(r'Ran [1-9]\d* tests? in ', body) and re.search(r'^OK$', body, flags=re.M)
                     for body in tests.values()), 'integration tests failed, skipped or absent')
    verified(re.search(r'^OK$', (BASE / 'logs/protocol-tests.txt').read_text(), flags=re.M),
             'protocol integration tests failed or were skipped')
    search = record('protocol/mage-search-cpu.json')
    verified(search['backend'] == 'mage-hybrid' and search['live'] is False and search['dimensions'] == 4096
             and search['documents'] == 100195 and len(search['sparse_control']) == 6, 'hybrid CPU control failed')
    sandbox = record('protocol/formal-sandbox-cpu.json')
    verified(sandbox['isolation_checked'] and sandbox['arithmetic_checked']
             and sandbox['image_id'] == record('protocol/deployment.json')['image_id'], 'formal tool control failed')
    shopping = record('protocol/mage-webshop-control.json')
    verified(shopping['protocol'] == 'mage-webshop-full-context-v2' and
             shopping['scorer_controls'] == {'matching': 1, 'nonmatching': 0}
             and shopping['separate_sessions'] and shopping['matching_asin'] != shopping['nonmatching_asin']
             and shopping['search_result_count'] > 0, 'native MAGE shopping controls failed')
    travel = record('protocol/travel-live-control.json')
    verified(travel['protocol'] == 'mage-travel-v3' and travel['groups_mapped'] == 270 and travel['separate_sessions']
             and set(travel['positive'].values()) == {1} and 0 in travel['empty'].values()
             and travel['scorer'] == 'MAGE TravelPlanEnv.score_travelers, changed slots'
             and travel['missing_unscored'], 'MAGE Travel controls failed')
    repos = {'MemoryArena': '6cd9de14b71915e39ac742a20dc33785e14b6aab', 'MAGE': '868e36bd3bdb378250f2f7457af5960193c9598c'}
    for repo, rev in repos.items():
        verified((BASE / 'repos' / repo / '.ready').read_text().strip() == rev, 'repository version changed: ' + repo)
    model = Path('/model')
    mapped = json.loads((model / 'model.safetensors.index.json').read_bytes())['weight_map']
    shards = sorted(set(mapped.values()))
    verified(len(shards) == 15 and all((model / shard).stat().st_size for shard in shards), 'missing model shards')
    verified(Path(service).is_file(), 'missing selected service executable')
    embedding = record('logs/embedding-config-probe.json')
    spec = record('deploy/assets/mage-embedding.json')
    verified(embedding['revision'] == spec['revision'] and embedding['tensor_parallel_size'] == 2
             and embedding['runner'] == 'pooling' and embedding['gpu_engine_started'] is False,
             'missing local embedding CPU verification')
    embedding_tp1 = record('logs/embedding-config-tp1-probe.json')
    verified(embedding_tp1 == dict(embedding, tensor_parallel_size=1, attention_heads_per_rank=32,
                                   kv_heads_per_rank=8), 'invalid single-GPU embedding CPU verification')
    files = {path: file_digest(BASE / path) for path in checks}
    for item in spec['items']:
        rel = 'assets/mage-embedding/' + item['member']
        if 'sha256' in item:
            verified(files[rel] == item['sha256'], 'embedding weight digest mismatch: ' + rel)
        else:
            raw = (BASE / rel).read_bytes()
            verified(hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() == item['git_oid'],
                     'embedding Git object mismatch: ' + rel)
    receipt = {
        'scope': 'prepared and CPU verified; requires live smoke with idle GPUs',
        'protocol': 'mage-full-context-reference-v5',
        'files': files,
        'local_embedding_tp2': embedding,
        'local_embedding_tp1': embedding_tp1,
        'shopping_protocol': 'mage-webshop-full-context-v2',
        'model_shards': shards,
        'shopping_worker_python': shop_worker,
        'shopping_service_python': service,
    }
    target = BASE / 'protocol/cpu-ready.json'
    temp = target.with_suffix('.pending')
    temp.write_text(json.dumps(receipt, indent=2) + '\n')
    temp.replace(target)
    print(target)


if __name__ == '__main__':
    main()
