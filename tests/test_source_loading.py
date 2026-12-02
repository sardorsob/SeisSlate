"""Exercise source decode delivery through the real Qt event loop."""

import importlib.util
from pathlib import Path
from threading import Event, get_ident
from time import monotonic
from unittest import TestCase, skipUnless
from unittest.mock import patch


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
ORIGINAL = FIXTURES / "original.mseed"
CALIBRATION = FIXTURES / "calibration.mseed"


@skipUnless(importlib.util.find_spec("PyQt5"), "Install SeisSlate with the desktop extra")
class SourceLoaderTest(TestCase):
    def setUp(self):
        from PyQt5.QtCore import QThreadPool
        from PyQt5.QtWidgets import QApplication

        from seisslate.source_loading import SourceLoader

        self.app = QApplication.instance() or QApplication([])
        self.loader = SourceLoader(self.app)
        self.addCleanup(self.loader.deleteLater)
        self.addCleanup(QThreadPool.globalInstance().waitForDone, 5000)
        self.addCleanup(self.loader.close)

    def wait_until(self, condition):
        from PyQt5.QtTest import QTest

        deadline = monotonic() + 5
        while not condition() and monotonic() < deadline:
            QTest.qWait(10)
        self.assertTrue(condition())

    def hold_decode(self, hold_path):
        from seisslate.sources import load_source

        started, release = Event(), Event()
        calls = []

        def blocking_decode(path):
            calls.append(path)
            if path == hold_path:
                started.set()
                if not release.wait(5):
                    raise TimeoutError("Test did not release held decode")
            return load_source(path)

        decode = patch("seisslate.source_loading.load_source", blocking_decode)
        self.addCleanup(decode.stop)
        self.addCleanup(release.set)
        decode.start()
        return started, release, calls

    def test_pair_decodes_off_thread_and_delivers_in_order_on_gui_thread(self):
        from seisslate.sources import load_source

        decoder_threads, delivered, errors = [], [], []

        def decode(path):
            decoder_threads.append(get_ident())
            return load_source(path)

        with patch("seisslate.source_loading.load_source", decode):
            self.loader.start(
                [CALIBRATION, ORIGINAL],
                lambda sources: delivered.append((get_ident(), sources)),
                errors.append,
            )
            self.wait_until(lambda: delivered or errors)

        self.assertEqual(errors, [])
        self.assertEqual(len(decoder_threads), 2)
        self.assertNotIn(get_ident(), decoder_threads)
        thread, sources = delivered[0]
        self.assertEqual(thread, get_ident())
        self.assertEqual([source.path for source in sources], [CALIBRATION, ORIGINAL])

    def test_new_request_replaces_pending_decode_and_suppresses_stale_completion(self):
        started, release, calls = self.hold_decode(ORIGINAL)
        stale, delivered, errors = [], [], []
        self.loader.start([ORIGINAL], stale.append, stale.append)
        self.assertTrue(started.wait(5))

        self.loader.start([FIXTURES / "obsolete.mseed"], stale.append, stale.append)
        self.loader.start([CALIBRATION], delivered.append, errors.append)
        self.app.processEvents()
        self.assertEqual(calls, [ORIGINAL])
        release.set()
        self.wait_until(lambda: delivered or errors)

        self.assertEqual(errors, [])
        self.assertEqual(stale, [])
        self.assertEqual(calls, [ORIGINAL, CALIBRATION])
        self.assertEqual(delivered[0][0].path, CALIBRATION)

    def test_cancel_drops_active_result_and_pending_request_and_allows_retry(self):
        from PyQt5.QtCore import QThreadPool

        started, release, calls = self.hold_decode(ORIGINAL)
        stale, delivered, errors = [], [], []
        self.loader.start([ORIGINAL], stale.append, stale.append)
        self.assertTrue(started.wait(5))
        self.loader.start([FIXTURES / "obsolete.mseed"], stale.append, stale.append)

        self.loader.cancel()
        release.set()
        self.assertTrue(QThreadPool.globalInstance().waitForDone(5000))
        self.app.processEvents()
        self.assertEqual(calls, [ORIGINAL])
        self.assertEqual(stale, [])

        self.loader.start([CALIBRATION], delivered.append, errors.append)
        self.wait_until(lambda: delivered or errors)
        self.assertEqual(errors, [])
        self.assertEqual(delivered[0][0].path, CALIBRATION)

    def test_failed_pair_delivers_error_on_gui_thread_and_allows_retry(self):
        delivered, errors = [], []
        self.loader.start(
            [ORIGINAL, FIXTURES / "missing.mseed"],
            delivered.append,
            lambda error: errors.append((get_ident(), error)),
        )
        self.wait_until(lambda: errors or delivered)

        self.assertEqual(delivered, [])
        thread, error = errors[0]
        self.assertEqual(thread, get_ident())
        self.assertIsInstance(error, FileNotFoundError)

        self.loader.start([CALIBRATION], delivered.append, errors.append)
        self.wait_until(lambda: delivered or len(errors) > 1)
        self.assertEqual(len(errors), 1)
        self.assertEqual(delivered[0][0].path, CALIBRATION)

    def test_close_while_decoding_drops_callbacks_and_prevents_future_requests(self):
        from PyQt5.QtCore import QThreadPool

        started, release, calls = self.hold_decode(ORIGINAL)
        stale = []
        self.loader.start([ORIGINAL], stale.append, stale.append)
        self.assertTrue(started.wait(5))
        self.loader.start([CALIBRATION], stale.append, stale.append)

        self.loader.close()
        self.loader.close()
        self.assertGreater(QThreadPool.globalInstance().activeThreadCount(), 0)
        self.assertEqual(calls, [ORIGINAL])
        self.assertEqual(stale, [])
        with self.assertRaises(RuntimeError):
            self.loader.start([CALIBRATION], stale.append, stale.append)
        release.set()
        self.assertTrue(QThreadPool.globalInstance().waitForDone(5000))
        self.app.processEvents()
        self.assertEqual(calls, [ORIGINAL])
        self.assertEqual(stale, [])

    def test_worker_can_finish_after_owner_is_destroyed(self):
        from PyQt5 import sip
        from PyQt5.QtCore import QObject, QThreadPool

        from seisslate.source_loading import SourceLoader

        owner = QObject()
        loader = SourceLoader(owner)
        started, release, _ = self.hold_decode(ORIGINAL)
        stale = []
        loader.start([ORIGINAL], stale.append, stale.append)
        self.assertTrue(started.wait(5))

        loader.close()
        sip.delete(owner)
        del loader
        release.set()
        self.assertTrue(QThreadPool.globalInstance().waitForDone(5000))
        self.app.processEvents()
        self.assertEqual(stale, [])
