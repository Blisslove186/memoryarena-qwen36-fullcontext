"""Freeze the validated CPU deployment and selected Shopping service for launch."""
import argparse
import hashlib
import json
from pathlib import Path


BASE = Path('/study')
INPUTS = [
    'protocol/deployment.json', 'protocol/model-verified.json', 'deploy/check_weights.py', 'deploy/model-files.json',
    'protocol/manifest.json', 'protocol/search-probe.json', 'protocol/bm25-index.json',
    'protocol/travel-live-control.json', 'protocol/shopping-live-control.json',
    'logs/protocol-tests.txt', 'logs/final-worker-tests.txt', 'envs/actor/.verified',
    'logs/vllm-cli-schema.json', 'logs/vllm-freeze.txt', 'logs/bench-freeze.txt',
    'logs/worker-freeze.txt', 'logs/dependency-alignment.json', 'logs/model-config-probe.txt',
    'assets/.verified', 'repos/MemoryArena/.ready', 'repos/MAGE/.ready',
    'deploy/launch.py', 'deploy/inventory.py', 'deploy/runtime.sh', 'deploy/run-inside.sh',
    'assets/search-runtime/references.jsonl',
]


def record(path):
    return json.loads((BASE / path).read_bytes())


def verified(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-shopping-service', action='store_true')
    args = parser.parse_args()
    checks = INPUTS.copy()
    checks.extend(str(path.relative_to(BASE)) for path in sorted((BASE / 'code/full_context').rglob('*.py')))
    verified('code/full_context/runner.py' in checks, 'missing benchmark worker code')
    shop_worker = '/study/envs/bench/bin/python'
    service = shop_worker
    if args.legacy_shopping_service:
        checks.extend(['protocol/shopping-legacy-live-control.json', 'logs/shop-legacy-freeze.txt', 'deploy/shop-legacy-python.sh'])
        service = '/study/deploy/shop-legacy-python.sh'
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
    expected_python = '3.8.13' if args.legacy_shopping_service else live['shopping']['python']
    verified(live['shopping_service']['python'] == expected_python, 'audit must inspect the selected Shopping service')
    verified('\nOK\n' in (BASE / 'logs/final-worker-tests.txt').read_text(), 'worker integration tests failed')
    verified((BASE / 'logs/protocol-tests.txt').read_text().strip().endswith('OK'), 'protocol integration tests failed')
    search = record('protocol/search-probe.json')
    verified(search['canonical_references_matched'] == 221 and search['snippet_reproduced'], 'search index or canonical reference probe failed')
    verified(record('protocol/bm25-index.json')['documents'] == 100195, 'unexpected retrieval corpus size')
    shopping = record('protocol/shopping-live-control.json')
    verified(shopping['scorer_controls'] == {'matching': True, 'incompatible': False}, 'shopping scorer controls failed')
    if args.legacy_shopping_service:
        legacy = record('protocol/shopping-legacy-live-control.json')
        verified(legacy['python'] == '3.8.13' and legacy['live']['scorer_controls'] == shopping['scorer_controls'], 'legacy service controls failed')
        verified(legacy['spacy_model_wheel']['sha256'] == '7b1681d44181b1ae6517044c9beed90cb71faaa0d7dc92bf18fbe590847051d5', 'unexpected WebShop spaCy model wheel')
    travel = record('protocol/travel-live-control.json')['scorer_control']
    verified(len(travel['outcomes']) == 8 and sum(travel['outcomes'].values()) == 1, 'travel scorer control failed')
    repos = {'MemoryArena': '6cd9de14b71915e39ac742a20dc33785e14b6aab', 'MAGE': '868e36bd3bdb378250f2f7457af5960193c9598c'}
    for repo, rev in repos.items():
        verified((BASE / 'repos' / repo / '.ready').read_text().strip() == rev, 'repository version changed: ' + repo)
    model = Path('/model')
    mapped = json.loads((model / 'model.safetensors.index.json').read_bytes())['weight_map']
    shards = sorted(set(mapped.values()))
    verified(len(shards) == 15 and all((model / shard).stat().st_size for shard in shards), 'missing model shards')
    verified(Path(service).is_file(), 'missing selected service executable')
    receipt = {
        'scope': 'prepared and CPU verified; requires live smoke with idle GPUs',
        'files': {path: hashlib.sha256((BASE / path).read_bytes()).hexdigest() for path in checks},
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
