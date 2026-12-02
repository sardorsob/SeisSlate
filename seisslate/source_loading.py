"""Decode local waveform sources off the Workbench's Qt thread."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PyQt5.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal, pyqtSlot

from .sources import Source, load_source


class _DecodeSignals(QObject):
    finished = pyqtSignal(int, object)


class _DecodeTask(QRunnable):
    def __init__(self, generation: int, paths: tuple[str | Path, ...], signals: _DecodeSignals):
        super().__init__()
        self.generation = generation
        self.paths = paths
        self.signals = signals

    def run(self) -> None:
        try:
            outcome: tuple[Source, ...] | Exception = tuple(load_source(path) for path in self.paths)
        except Exception as error:
            outcome = error.with_traceback(None)
        self.signals.finished.emit(self.generation, outcome)


@dataclass(frozen=True)
class _Request:
    generation: int
    paths: tuple[str | Path, ...]
    on_success: Callable[[tuple[Source, ...]], None]
    on_error: Callable[[Exception], None]


class SourceLoader(QObject):
    """Keep one decode in flight and deliver only the latest request.

    Create and use the loader on the GUI thread, where its callbacks also run.
    Close it when its owner closes. In-flight reads finish in the shared Qt
    pool, including during process shutdown. Closing drops their callbacks
    immediately and lets the window close without waiting on the read.
    """

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._generation = 0
        self._latest: _Request | None = None
        self._running = False
        self._closed = False
        pool = QThreadPool.globalInstance()
        assert pool is not None
        self._pool = pool
        # The task retains this relay if the window is destroyed mid-read.
        self._signals = _DecodeSignals()
        self._signals.finished.connect(self._finished)

    def start(
        self,
        paths: Sequence[str | Path],
        on_success: Callable[[tuple[Source, ...]], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        """Submit a decode, replacing any earlier pending request and callbacks."""
        if self._closed:
            raise RuntimeError("The source loader is closed")
        self._generation += 1
        self._latest = _Request(self._generation, tuple(paths), on_success, on_error)
        if not self._running:
            self._submit(self._latest)

    def cancel(self) -> None:
        """Discard queued work and suppress delivery from an in-flight decode."""
        self._latest = None

    def close(self) -> None:
        """Cancel current work and permanently close the loader without waiting."""
        self._closed = True
        self.cancel()

    def _submit(self, request: _Request) -> None:
        self._running = True
        self._pool.start(_DecodeTask(request.generation, request.paths, self._signals))

    @pyqtSlot(int, object)
    def _finished(self, generation: int, outcome: tuple[Source, ...] | Exception) -> None:
        self._running = False
        request = self._latest
        if request is None:
            return
        if request.generation != generation:
            self._submit(request)
            return
        self._latest = None
        if isinstance(outcome, Exception):
            request.on_error(outcome)
        else:
            request.on_success(outcome)
