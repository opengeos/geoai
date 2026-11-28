"""Dock widget and shared helpers for observing GeoAI processing tasks."""

from __future__ import annotations

import uuid
from typing import Callable, Optional

from qgis.PyQt.QtCore import QObject, QThread, QTimer, Qt, pyqtSignal, pyqtSlot
from qgis.PyQt.QtWidgets import (
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..core.processing_monitor import (
    ProcessingMonitor,
    ProcessingTask,
    TaskStatus,
    format_elapsed,
    get_processing_monitor,
    task_context,
)


class MonitorSignalBridge(QObject):
    """Deliver worker lifecycle signals onto the dock's GUI thread."""

    def __init__(
        self,
        monitor: ProcessingMonitor,
        task_id: str,
        parent: Optional[QObject] = None,
        on_cancelled: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self._monitor = monitor
        self._task_id = task_id
        self._on_cancelled = on_cancelled
        self._was_cancelled = False
        self._cancel_notified = False

    def mark_cancelled(self) -> None:
        """Record cancellation independently of removable monitor task history."""
        self._was_cancelled = True

    @pyqtSlot()
    def started(self) -> None:
        """Forward worker start to the processing monitor."""
        self._monitor.start(self._task_id)

    @pyqtSlot(str)
    def progress(self, message: str) -> None:
        """Forward worker progress text to the processing monitor."""
        self._monitor.progress(self._task_id, str(message))

    @pyqtSlot(int, int, str)
    def epoch_progress(self, current: int, total: int, _metrics: str) -> None:
        """Forward epoch progress as a bounded percentage."""
        percent = round(current * 100 / total) if total else None
        self._monitor.progress(self._task_id, f"Epoch {current}/{total}", percent)

    def finished(self, *_args) -> None:
        """Forward successful worker completion to the monitor."""
        self._monitor.complete(self._task_id)

    def error(self, message) -> None:
        """Forward a worker error string to the monitor."""
        self._monitor.fail(self._task_id, str(message))

    @pyqtSlot(object)
    def exception(self, error) -> None:
        """Forward a worker exception object to the monitor."""
        self._monitor.fail(self._task_id, error)

    @pyqtSlot()
    def thread_finished(self) -> None:
        """Run cancellation recovery if needed and release bridge references."""
        callback = self._on_cancelled
        self._on_cancelled = None
        try:
            if callback is not None and not self._cancel_notified:
                task = self._monitor.get(self._task_id)
                if self._was_cancelled or (
                    task is not None and task.status == TaskStatus.CANCELLED
                ):
                    self._cancel_notified = True
                    callback()
        finally:
            self.deleteLater()


def monitor_qthread_worker(
    parent: QObject,
    worker,
    task_name: str,
    *,
    prefix: str = "task",
    monitor: Optional[ProcessingMonitor] = None,
    cancel_callback: Optional[Callable[[], None]] = None,
    on_cancelled: Optional[Callable[[], None]] = None,
    progress_signal=None,
    epoch_progress_signal=None,
) -> str:
    """Register a QThread worker in the shared ProcessingMonitor.

    Connects ``started``, ``progress``, ``finished``, and ``exception`` or
    ``error`` signals via a queued ``MonitorSignalBridge`` owned by ``parent``,
    binds ``task_id`` to the worker thread's context for VRAM telemetry
    attribution, and registers optional cancellation and recovery hooks.

    Args:
        parent: Parent QObject (usually the panel dock widget).
        worker: Worker object (typically a QThread subclass).
        task_name: Human-readable task label shown in the monitor.
        prefix: Short prefix used to construct the unique task ID.
        monitor: Optional explicit ProcessingMonitor instance.
        cancel_callback: Optional callable invoked if the user clicks Cancel
            Task in the monitor dock. Defaults to ``worker.cancel`` or
            ``worker.abort`` when available.
        on_cancelled: Optional GUI-thread callback invoked when a cancelled
            worker thread exits so panels can restore disabled controls.
        progress_signal: Optional signal override for progress messages.
        epoch_progress_signal: Optional signal emitting ``(current, total, metrics)``.

    Returns:
        The registered task ID.
    """
    mon = monitor if monitor is not None else get_processing_monitor()
    task_id = f"{prefix}-{uuid.uuid4().hex}"
    mon.submit(task_id, task_name)

    bridge = MonitorSignalBridge(mon, task_id, parent, on_cancelled=on_cancelled)

    if cancel_callback is None:
        if hasattr(worker, "cancel") and callable(getattr(worker, "cancel")):
            cancel_callback = worker.cancel
        elif hasattr(worker, "abort") and callable(getattr(worker, "abort")):
            cancel_callback = worker.abort
    if cancel_callback is not None:

        def _wrapped_cancel(_cb=cancel_callback, _bridge=bridge) -> None:
            _bridge.mark_cancelled()
            _cb()

        mon.register_cancel_callback(task_id, _wrapped_cancel)

    orig_run = getattr(worker, "run", None)
    if callable(orig_run) and not getattr(worker, "_monitor_run_wrapped", False):

        def _monitored_run(_orig=orig_run, _tid=task_id):
            with task_context(_tid):
                return _orig()

        worker.run = _monitored_run
        worker._monitor_run_wrapped = True

    started_sig = getattr(worker, "started", None)
    if started_sig is not None:
        started_sig.connect(bridge.started)

    prog_sig = (
        progress_signal
        if progress_signal is not None
        else getattr(worker, "progress", None)
    )
    if prog_sig is not None:
        prog_sig.connect(bridge.progress)

    if epoch_progress_signal is not None:
        epoch_progress_signal.connect(bridge.epoch_progress)

    finished_sig = getattr(worker, "finished", None)
    if finished_sig is not None:
        finished_sig.connect(bridge.finished)

    exception_sig = getattr(worker, "exception", None)
    error_sig = getattr(worker, "error", None)
    if exception_sig is not None:
        exception_sig.connect(bridge.exception)
    elif error_sig is not None:
        error_sig.connect(bridge.error)

    if isinstance(worker, QThread):
        QThread.finished.__get__(worker, QThread).connect(bridge.thread_finished)

    worker._processing_monitor_bridge = bridge
    worker._processing_monitor_task_id = task_id
    return task_id


def cancel_monitored_worker(
    worker,
    was_running: Optional[bool] = None,
    monitor: Optional[ProcessingMonitor] = None,
    *,
    force: bool = False,
) -> None:
    """Mark a monitored worker's task cancelled if it stopped before finishing.

    Args:
        worker: Monitored worker instance (may be None).
        was_running: Optional pre-captured running state before teardown.
        monitor: Optional explicit ProcessingMonitor instance.
        force: When True (e.g., after cleanup explicitly aborted the worker),
            reconcile any still-active monitor entry even if the thread exited
            before ``was_running`` was read. Terminal monitor entries are always
            preserved.
    """
    if worker is None:
        return
    task_id = getattr(worker, "_processing_monitor_task_id", None)
    if not task_id:
        return
    if force:
        mon = monitor if monitor is not None else get_processing_monitor()
        mon.cancel(task_id)
        return
    if was_running is None:
        is_running = getattr(worker, "isRunning", lambda: False)
        was_running = is_running()
    is_finished = getattr(worker, "isFinished", lambda: False)
    if was_running or not is_finished():
        mon = monitor if monitor is not None else get_processing_monitor()
        mon.cancel(task_id)


class ProcessingMonitorDockWidget(QDockWidget):
    """Display lifecycle, timing, progress, errors and optional GPU metrics."""

    _refresh_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__("AI Processing Monitor", parent)
        self.setObjectName("GeoAIProcessingMonitorDock")
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self._monitor = get_processing_monitor()
        self._selected_task_id: Optional[str] = None
        self._items = {}
        self._build_ui()

        self._refresh_requested.connect(self.refresh)

        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self.refresh)
        self.refresh()

    def _on_monitor_changed(self) -> None:
        """Thread-safe listener that routes monitor updates onto the GUI thread."""
        if QThread.currentThread() == self.thread():
            self.refresh()
        else:
            self._refresh_requested.emit()

    def _build_ui(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(5, 5, 5, 5)

        self.task_list = QListWidget()
        self.task_list.currentItemChanged.connect(self._selection_changed)
        layout.addWidget(self.task_list)

        self.status_label = QLabel("No task selected")
        layout.addWidget(self.status_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        self.elapsed_label = QLabel("Elapsed: 00:00:00")
        layout.addWidget(self.elapsed_label)
        self.time_label = QLabel("Start: -\nEnd: -")
        layout.addWidget(self.time_label)
        self.gpu_label = QLabel("GPU: unavailable")
        self.gpu_label.setWordWrap(True)
        layout.addWidget(self.gpu_label)
        self.details_text = QTextEdit()
        self.details_text.setReadOnly(True)
        layout.addWidget(self.details_text)

        buttons = QHBoxLayout()
        self.cancel_button = QPushButton("Cancel Task")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._on_cancel_clicked)
        buttons.addWidget(self.cancel_button)

        self.clear_button = QPushButton("Clear finished")
        self.clear_button.clicked.connect(self._monitor.clear_finished)
        buttons.addWidget(self.clear_button)
        layout.addLayout(buttons)
        self.setWidget(widget)

    def _on_cancel_clicked(self) -> None:
        """Cancel the selected cancellable task (or active task)."""
        if self._selected_task_id and self._monitor.is_cancellable(
            self._selected_task_id
        ):
            self._monitor.cancel_task(self._selected_task_id)
        else:
            self._monitor.cancel_active_task()
        self.refresh()

    def refresh(self):
        tasks = self._monitor.snapshot()
        selected = self._selected_task_id
        task_ids = {task.task_id for task in tasks}
        self.task_list.blockSignals(True)
        for task in tasks:
            item = self._items.get(task.task_id)
            if item is None:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, task.task_id)
                self.task_list.addItem(item)
                self._items[task.task_id] = item
            item.setText(f"{task.name} - {task.status.value}")
        for task_id in tuple(self._items):
            if task_id not in task_ids:
                item = self._items.pop(task_id)
                row = self.task_list.row(item)
                if row >= 0:
                    self.task_list.takeItem(row)
        self.task_list.blockSignals(False)
        if selected in self._items:
            self._selected_task_id = selected
        elif tasks:
            self._selected_task_id = tasks[-1].task_id
        else:
            self._selected_task_id = None
            self._show_task(None)
        if self._selected_task_id is not None:
            self.task_list.blockSignals(True)
            self.task_list.setCurrentItem(self._items[self._selected_task_id])
            self.task_list.blockSignals(False)
            self._show_task(self._monitor.get(self._selected_task_id))

    def _selection_changed(self, current, _previous):
        self._selected_task_id = (
            current.data(Qt.ItemDataRole.UserRole) if current else None
        )
        self._show_task(self._monitor.get(self._selected_task_id))

    def _show_task(self, task: Optional[ProcessingTask]):
        if task is None:
            self.status_label.setText("No task selected")
            self.progress_bar.setVisible(False)
            self.elapsed_label.setText("Elapsed: 00:00:00")
            self.time_label.setText("Start: -\nEnd: -")
            self.gpu_label.setText("GPU: unavailable")
            self.cancel_button.setEnabled(False)
            self.details_text.clear()
            return

        self.status_label.setText(f"Status: {task.status.value}")
        self.cancel_button.setEnabled(self._monitor.is_cancellable(task.task_id))
        if task.progress is None:
            if task.status in (TaskStatus.QUEUED, TaskStatus.RUNNING):
                self.progress_bar.setVisible(True)
                self.progress_bar.setRange(0, 0)
            else:
                self.progress_bar.setVisible(False)
        else:
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(task.progress)
        self.elapsed_label.setText(f"Elapsed: {format_elapsed(task.elapsed_seconds)}")
        self.time_label.setText(
            f"Start: {self._format_timestamp(task.started_timestamp)}\n"
            f"End: {self._format_timestamp(task.ended_timestamp)}"
        )
        if task.gpu and task.gpu.available:
            alloc_str = self._format_bytes(task.gpu.allocated_bytes)
            if task.gpu.total_bytes is not None:
                alloc_str = f"{alloc_str} / {self._format_bytes(task.gpu.total_bytes)}"
            peak_line = (
                f"Peak allocated: {self._format_bytes(task.gpu.peak_allocated_bytes)}"
            )
            if task.gpu.ram_mb is not None:
                peak_line = f"{peak_line} | Worker RAM: {task.gpu.ram_mb:.1f} MB"
            self.gpu_label.setText(
                f"GPU: {task.gpu.device_name}\n"
                f"Allocated: {alloc_str} | "
                f"Reserved: {self._format_bytes(task.gpu.reserved_bytes)}\n"
                f"{peak_line}"
            )
        else:
            reason = task.gpu.unavailable_reason if task.gpu else "not measured"
            gpu_text = f"GPU: unavailable ({reason})"
            if task.gpu and task.gpu.ram_mb is not None:
                gpu_text = f"{gpu_text}\nWorker RAM: {task.gpu.ram_mb:.1f} MB"
            self.gpu_label.setText(gpu_text)
        details = task.progress_message
        if task.error_summary:
            details = f"{details}\n\nError: {task.error_summary}".strip()
        if task.error_details:
            details = f"{details}\n\nTechnical details:\n{task.error_details}".strip()
        if self.details_text.toPlainText() != details:
            self.details_text.setPlainText(details)

    @staticmethod
    def _format_timestamp(value) -> str:
        if value is None:
            return "-"
        return value.strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _format_bytes(value: Optional[int]) -> str:
        if value is None:
            return "-"
        return f"{value / (1024 ** 2):.1f} MB"

    def cleanup(self):
        """Stop the refresh timer and detach from the processing monitor."""
        self._timer.stop()
        self._monitor.remove_listener(self._on_monitor_changed)

    def closeEvent(self, event):
        self.cleanup()
        super().closeEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._monitor.add_listener(self._on_monitor_changed)
        self.refresh()
        self._timer.start()

    def hideEvent(self, event):
        self.cleanup()
        super().hideEvent(event)
