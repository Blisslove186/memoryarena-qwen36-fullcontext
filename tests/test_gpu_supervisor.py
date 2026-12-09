"""Exercise the host GPU supervisor with a CPU-only, in-memory Docker engine."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
deploy = root / 'deploy' if (root / 'deploy').is_dir() else root.parent / 'deploy'
sys.path.insert(0, str(deploy))
import launch


class StubDocker:
    own = 'a' * 64
    other = 'b' * 64

    def __init__(self):
        self.created = False
        self.running = False
        self.foreign_alive = True
        self.actions = []

    def __call__(self, *args, **_kwargs):
        command = args[0]
        self.actions.append(command)
        if command == 'create':
            self.created = True
            return self.own
        if command == 'start':
            assert args[-1] == self.own
            self.running = True
            return self.own
        if command == 'ps':
            assert 'label=org.memoryarena.fullcontext.launch=cpu-test' in args
            return self.own if self.created else ''
        assert args[-1] == self.own
        if command == 'inspect':
            return json.dumps({'Running': self.running, 'Status': 'running' if self.running else 'exited', 'ExitCode': 0})
        if command == 'stop':
            self.running = False
            return self.own
        if command == 'rm':
            assert not self.running
            self.created = False
            return self.own
        raise AssertionError(args)


class SupervisorTests(unittest.TestCase):
    label = 'org.memoryarena.fullcontext.launch=cpu-test'

    def run_supervised(self, engine, telemetry):
        with patch.object(launch, 'docker', side_effect=engine), patch.object(launch, 'foreign_compute', side_effect=telemetry):
            launch.supervise(['create', '--label', self.label], self.label, ['GPU-test'], poll_seconds=0)

    def test_normal_exit_and_name_reuse(self):
        engine = StubDocker()
        def finish(*_):
            engine.running = False
            return set()
        self.run_supervised(engine, finish)
        self.assertFalse(engine.created)
        self.assertNotIn('stop', engine.actions)

    def test_telemetry_failure_or_interrupt_cleans_only_own(self):
        for exc in (KeyboardInterrupt(), subprocess.TimeoutExpired('nvidia-smi', 8), RuntimeError('docker top failed')):
            with self.subTest(error=type(exc)):
                engine = StubDocker()
                with self.assertRaises(type(exc)):
                    self.run_supervised(engine, exc)
                self.assertEqual(engine.actions[-3:], ['stop', 'rm', 'ps'])
                self.assertFalse(engine.created)
                self.assertTrue(engine.foreign_alive)

    def test_concurrent_foreign_compute_causes_cleanup(self):
        engine = StubDocker()
        with self.assertRaisesRegex(RuntimeError, 'Another process'):
            self.run_supervised(engine, [{'4123'}, {'4123'}])
        self.assertFalse(engine.created)
        self.assertTrue(engine.foreign_alive)

    @unittest.skipUnless(hasattr(signal, 'SIGHUP'), 'Unix SSH hang-up signal')
    def test_ssh_disconnect_signal(self):
        engine = StubDocker()
        def disconnect(*_):
            os.kill(os.getpid(), signal.SIGHUP)
            return set()
        with self.assertRaises(SystemExit) as stopped:
            self.run_supervised(engine, disconnect)
        self.assertEqual(stopped.exception.code, 128 + signal.SIGHUP)
        self.assertFalse(engine.created)

    def test_start_timeout_after_daemon_has_started(self):
        engine = StubDocker()
        def interrupted(*args, **kwargs):
            result = engine(*args, **kwargs)
            if args[0] == 'start':
                raise subprocess.TimeoutExpired('docker start', 120)
            return result
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_supervised(interrupted, [])
        self.assertFalse(engine.created)
        self.assertTrue(engine.foreign_alive)

    def test_cleanup_retries_after_daemon_disconnect(self):
        engine = StubDocker()
        first_query = True
        def transient(*args, **kwargs):
            nonlocal first_query
            if args[0] == 'ps' and first_query:
                first_query = False
                raise OSError('docker temporarily unavailable')
            return engine(*args, **kwargs)
        with patch.object(launch.time, 'sleep'), self.assertRaises(KeyboardInterrupt):
            self.run_supervised(transient, KeyboardInterrupt())
        self.assertFalse(engine.created)
        self.assertFalse(first_query)


if __name__ == '__main__':
    unittest.main()
