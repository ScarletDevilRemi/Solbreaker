from contextlib import contextmanager
import multiprocessing
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from solbreaker import bot_training_output as store


NAMES = ('movement-policy.json', 'target-policy.json', 'training-report.json')


def generation(tag):
    return {name: (tag + ':' + name).encode() for name in NAMES}


def writer(output, tag, mode, pipe=None):
    """Separate processes exercise the same kernel file lock used by the CLI."""
    original = os.replace
    try_lock = store._try_lock
    contention_reported = False
    def replace(src, dst):
        result = original(src, dst)
        if Path(src).parent.name == 'new' and Path(dst) == Path(output) / NAMES[0]:
            if mode == 'crash':
                os._exit(29)
            if mode == 'pause':
                pipe.send('paused')
                if not pipe.poll(10) or pipe.recv() != 'resume':
                    raise RuntimeError('Publication test did not resume writer')
        return result
    def observe_lock(path, **kwargs):
        nonlocal contention_reported
        lock = try_lock(path, **kwargs)
        if lock is None and mode == 'contend' and not contention_reported:
            pipe.send('contending')
            contention_reported = True
        return lock
    with patch.object(store.os, 'replace', replace), patch.object(store, '_try_lock', observe_lock):
        store.publish_training(output, generation(tag))


@contextmanager
def running_writer(output, tag, mode):
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=writer, args=(output, tag, mode, child))
    try:
        with child:
            worker.start()
        yield parent
        worker.join(10)
        if worker.exitcode != 0:
            raise AssertionError(f'Publication writer did not exit cleanly: {worker.exitcode}')
    finally:
        parent.close()
        if worker.pid is not None and worker.is_alive():
            worker.terminate()
            worker.join(2)
        worker.close()


class PublicationTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / 'shared output'
        self.root.mkdir()
        self.unrelated = self.root / 'notes.txt'
        self.unrelated.write_text('leave this file alone')

    def assert_generation(self, tag):
        self.assertEqual({name: (self.root / name).read_bytes() for name in NAMES}, generation(tag))
        self.assertEqual(self.unrelated.read_text(), 'leave this file alone')
        self.assertFalse((self.root / store._JOURNAL).exists())
        self.assertEqual(list(self.root.glob(store._STAGE + '*')), [])

    def test_failed_partial_publication_restores_both_prior_files_and_absence(self):
        prior = generation('prior')
        del prior[NAMES[0]]
        store.publish_training(self.root, prior)
        original = os.replace
        def fail(src, dst):
            if Path(src).parent.name == 'new' and Path(dst) == self.root / NAMES[-1]:
                raise OSError('simulated interrupted publication')
            return original(src, dst)
        with patch.object(store.os, 'replace', fail), self.assertRaisesRegex(OSError, 'interrupted'):
            store.publish_training(self.root, generation('new'))
        self.assertFalse((self.root / NAMES[0]).exists())
        self.assertEqual({name: (self.root / name).read_bytes() for name in prior}, prior)
        self.assertEqual(self.unrelated.read_text(), 'leave this file alone')
        self.assertFalse((self.root / store._JOURNAL).exists())
        self.assertEqual(list(self.root.glob(store._STAGE + '*')), [])

    def test_concurrent_writers_serialize_matching_filenames(self):
        with running_writer(self.root, 'first', 'pause') as first:
            self.assertTrue(first.poll(10))
            self.assertEqual(first.recv(), 'paused')
            with running_writer(self.root, 'second', 'contend') as second:
                try:
                    self.assertTrue(second.poll(10))
                    self.assertEqual(second.recv(), 'contending')
                finally:
                    first.send('resume')
        self.assert_generation('second')

    def test_reader_waits_for_whole_generation_after_first_visible_replace(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        waited = threading.Event()
        store.publish_training(self.root, generation('prior'))
        try_lock = store._try_lock
        def observed(path, **kwargs):
            result = try_lock(path, **kwargs)
            if result is None and kwargs.get('shared'):
                waited.set()
            return result
        def read():
            with store.stable_training_sources([self.root / name for name in NAMES]) as snapshot:
                return [p.read_bytes() for p in snapshot]
        with running_writer(self.root, 'new', 'pause') as child:
            self.assertTrue(child.poll(10))
            self.assertEqual(child.recv(), 'paused')
            with patch.object(store, '_try_lock', observed), ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(read)
                try:
                    self.assertTrue(waited.wait(10))
                finally:
                    child.send('resume')
                self.assertEqual(future.result(timeout=10), list(generation('new').values()))

    def test_next_publish_recovers_abrupt_exit_before_staging(self):
        store.publish_training(self.root, generation('prior'))
        child = multiprocessing.get_context('spawn').Process(target=writer, args=(self.root, 'new', 'crash'))
        child.start()
        child.join(10)
        self.assertEqual(child.exitcode, 29)
        self.assertTrue((self.root / store._JOURNAL).exists())
        with store.stable_training_sources([self.root / name for name in NAMES]) as snapshot:
            self.assertEqual([path.read_bytes() for path in snapshot], list(generation('prior').values()))
        # Fail before the next generation is ready. The complete prior result
        # must have been restored by recovery regardless.
        with patch.object(store, 'atomic_write', side_effect=OSError('out of space')), self.assertRaises(OSError):
            store.publish_training(self.root, generation('later'))
        self.assert_generation('prior')

    def test_unrelated_journal_collision_does_not_overwrite_contents(self):
        journal = self.root / store._JOURNAL
        journal.write_text('unrelated')
        with self.assertRaises(ValueError):
            store.publish_training(self.root, generation('new'))
        self.assertEqual(journal.read_text(), 'unrelated')
        self.assertEqual(self.unrelated.read_text(), 'leave this file alone')
