#!/usr/bin/env python3
"""
PokerEval GUI
Texas Hold'em equity calculator for hands and ranges (PySide6)
"""

import copy
import sys
import threading
from typing import List, Optional

from PySide6.QtCore import QSettings, QThread, Qt, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget
)

from hand_ranges import describe, format_range, parse_range
from poker_engine import (
    CATEGORY_NAMES, EquityError, EquityResult, cards_str, enumerate_equity, enumeration_size,
    monte_carlo_equity, parse_cards,
)
from pokereval_widgets import ERROR_STYLE, CardPickerDialog, RangeDialog

SETTINGS_ORG, SETTINGS_APP = "PokerEval", "PokerEval"
MAX_PLAYERS = 10
AUTO_EXACT_LIMIT = 5_000_000          # Evaluate enumerates up to this many games, samples above it

MODE_AUTO, MODE_EXACT, MODE_SAMPLE = "auto", "exact", "sample"


class EquityWorker(QThread):
    """Runs one equity calculation off the GUI thread."""

    progress = Signal(object)          # EquityResult snapshot
    finished_result = Signal(object)   # EquityResult
    failed = Signal(str)

    def __init__(self, ranges, board, dead, mode: str, trials: int):
        super().__init__()
        self._args = (ranges, board, dead)
        self._mode = mode
        self._trials = trials
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        ranges, board, dead = self._args
        common = dict(progress=lambda r: self.progress.emit(copy.deepcopy(r)),
                      cancelled=self._stop.is_set)
        try:
            exact = self._mode == MODE_EXACT or (
                self._mode == MODE_AUTO
                and enumeration_size(ranges, board, dead, AUTO_EXACT_LIMIT) <= AUTO_EXACT_LIMIT)
            if exact:
                result = enumerate_equity(ranges, board, dead, **common)
            else:
                result = monte_carlo_equity(ranges, board, dead, trials=self._trials, **common)
            self.finished_result.emit(result)
        except EquityError as e:
            self.failed.emit(str(e))


class PlayerRow:
    """Widgets for one player: range text, editor button and results."""

    def __init__(self, index: int):
        self.index = index
        self.label = QLabel(f"Player {index + 1}")
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("hand or range, e.g. AhKh or TT+, AQs+")
        self.range_btn = QPushButton("Range…")
        self.combos = QLabel()
        self.combos.setStyleSheet("color: #666;")
        self.equity = QLabel()
        self.equity.setStyleSheet("font-weight: bold;")
        self.win = QLabel()
        self.tie = QLabel()
        for lbl in (self.equity, self.win, self.tie):
            lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            lbl.setMinimumWidth(64)

    def text(self) -> str:
        return self.edit.text().strip()

    def clear_results(self):
        for lbl in (self.equity, self.win, self.tie):
            lbl.setText("")


class PokerEvalGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PokerEval")
        self._worker: Optional[EquityWorker] = None
        self._active_rows: List[PlayerRow] = []
        self._last_result: Optional[EquityResult] = None
        self._settings = QSettings(SETTINGS_ORG, SETTINGS_APP)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.addWidget(self._build_players())
        layout.addWidget(self._build_cards())
        layout.addLayout(self._build_controls())
        layout.addWidget(self._build_status())
        layout.addWidget(self._build_details())

        QShortcut(QKeySequence("Ctrl+Return"), self, self.evaluate)
        QShortcut(QKeySequence("Escape"), self, self.stop)
        self._load_settings()
        self._refresh_inputs()
        self.resize(780, 0)

    # -- layout ------------------------------------------------------------
    def _build_players(self) -> QGroupBox:
        box = QGroupBox("Players")
        grid = QGridLayout(box)
        for col, title in enumerate(("", "Hand / range", "", "", "Equity", "Win", "Tie")):
            if title:
                hdr = QLabel(title)
                hdr.setStyleSheet("color: #666;")
                grid.addWidget(hdr, 0, col, Qt.AlignRight if col >= 4 else Qt.AlignLeft)
        self.rows = []
        for i in range(MAX_PLAYERS):
            row = PlayerRow(i)
            row.edit.textChanged.connect(self._refresh_inputs)
            row.range_btn.clicked.connect(lambda _=False, r=row: self._edit_range(r))
            for col, w in enumerate((row.label, row.edit, row.range_btn, row.combos,
                                     row.equity, row.win, row.tie)):
                grid.addWidget(w, i + 1, col)
            self.rows.append(row)
        grid.setColumnStretch(1, 1)
        grid.setColumnMinimumWidth(3, 120)
        return box

    def _build_cards(self) -> QGroupBox:
        box = QGroupBox("Cards")
        grid = QGridLayout(box)
        self.board_edit = QLineEdit()
        self.board_edit.setPlaceholderText("flop, turn, river, e.g. Ks7d2h")
        self.dead_edit = QLineEdit()
        self.dead_edit.setPlaceholderText("cards out of play")
        for row, (name, edit, limit) in enumerate((("Board", self.board_edit, 5),
                                                   ("Dead", self.dead_edit, None))):
            btn = QPushButton("Cards…")
            btn.clicked.connect(lambda _=False, e=edit, n=name, m=limit: self._pick_cards(e, n, m))
            edit.textChanged.connect(self._refresh_inputs)
            grid.addWidget(QLabel(name), row, 0)
            grid.addWidget(edit, row, 1)
            grid.addWidget(btn, row, 2)
        return box

    def _build_controls(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.evaluate_btn = QPushButton("Evaluate")
        self.evaluate_btn.setToolTip("Exact when it's quick, otherwise Monte Carlo (Ctrl+Enter)")
        self.evaluate_btn.setStyleSheet(
            "QPushButton { background-color: #2f6fd6; color: white; font-size: 14px;"
            " padding: 6px 18px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #3f7fe6; }"
            "QPushButton:disabled { background-color: #9db7e6; }")
        self.exact_btn = QPushButton("Enumerate all")
        self.exact_btn.setToolTip("Every possible deal; can be slow with wide ranges")
        self.sample_btn = QPushButton("Monte Carlo")
        self.trials = QSpinBox()
        self.trials.setRange(10_000, 100_000_000)
        self.trials.setSingleStep(100_000)
        self.trials.setGroupSeparatorShown(True)
        self.trials.setValue(1_000_000)
        self.trials.setSuffix(" games")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.clear_btn = QPushButton("Clear all")
        self.copy_btn = QPushButton("Copy results")

        self.evaluate_btn.clicked.connect(self.evaluate)
        self.exact_btn.clicked.connect(lambda: self._start(MODE_EXACT))
        self.sample_btn.clicked.connect(lambda: self._start(MODE_SAMPLE))
        self.stop_btn.clicked.connect(self.stop)
        self.clear_btn.clicked.connect(self._clear_all)
        self.copy_btn.clicked.connect(self._copy_results)

        for w in (self.evaluate_btn, self.exact_btn, self.sample_btn, self.trials, self.stop_btn):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.copy_btn)
        row.addWidget(self.clear_btn)
        return row

    def _build_status(self) -> QWidget:
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        self.status = QLabel("Enter at least two hands or ranges.")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumWidth(160)
        self.progress.setVisible(False)
        row.addWidget(self.status, 1)
        row.addWidget(self.progress)
        return w

    def _build_details(self) -> QGroupBox:
        box = QGroupBox("Hand types made by the river")
        self.details = QLabel()
        self.details.setTextFormat(Qt.RichText)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        QVBoxLayout(box).addWidget(self.details)
        return box

    # -- inputs ------------------------------------------------------------
    def _parse_inputs(self):
        """Validate every field, mark bad ones, and return (rows, ranges, board, dead) or None."""
        ok = True
        rows, ranges = [], []
        for row in self.rows:
            if not row.text():
                row.edit.setStyleSheet("")
                row.combos.setText("")
                continue
            try:
                combos = parse_range(row.text())
                if not combos:
                    raise ValueError("Empty range")
                row.edit.setStyleSheet("")
                row.edit.setToolTip("")
                row.combos.setText(describe(combos))
                rows.append(row)
                ranges.append(sorted(combos))
            except ValueError as e:
                ok = False
                row.edit.setStyleSheet(ERROR_STYLE)
                row.edit.setToolTip(str(e))
                row.combos.setText("")
        cards = []
        for edit in (self.board_edit, self.dead_edit):
            try:
                cards.append(parse_cards(edit.text()))
                edit.setStyleSheet("")
                edit.setToolTip("")
            except ValueError as e:
                ok = False
                cards.append([])
                edit.setStyleSheet(ERROR_STYLE)
                edit.setToolTip(str(e))
        if len(cards[0]) > 5 or len(cards[0]) in (1, 2):
            ok = False
            self.board_edit.setStyleSheet(ERROR_STYLE)
            self.board_edit.setToolTip("The board is 0, 3, 4 or 5 cards")
        if not ok:
            return None
        return rows, ranges, cards[0], cards[1]

    def _refresh_inputs(self):
        if self._worker is None:
            parsed = self._parse_inputs()
            ready = parsed is not None and len(parsed[1]) >= 2
            for btn in (self.evaluate_btn, self.exact_btn, self.sample_btn):
                btn.setEnabled(ready)

    def _edit_range(self, row: PlayerRow):
        dlg = RangeDialog(f"Player {row.index + 1} range", row.text(), self)
        if dlg.exec():
            row.edit.setText(dlg.range_text())

    def _pick_cards(self, edit: QLineEdit, name: str, limit: Optional[int]):
        other = self.dead_edit if edit is self.board_edit else self.board_edit
        try:
            current, unavailable = parse_cards(edit.text()), parse_cards(other.text())
        except ValueError:
            current, unavailable = [], []
        dlg = CardPickerDialog(f"{name} cards", current, limit, unavailable, self)
        if dlg.exec():
            edit.setText(cards_str(dlg.cards()))

    # -- running -----------------------------------------------------------
    def evaluate(self):
        self._start(MODE_AUTO)

    def _start(self, mode: str):
        if self._worker is not None:
            return
        parsed = self._parse_inputs()
        if parsed is None or len(parsed[1]) < 2:
            return
        rows, ranges, board, dead = parsed
        self._active_rows = rows
        for row in self.rows:
            row.clear_results()
        self.details.setText("")
        self._save_settings()

        self._worker = EquityWorker(ranges, board, dead, mode, self.trials.value())
        self._worker.progress.connect(self._show_result)
        self._worker.finished_result.connect(self._finished)
        self._worker.failed.connect(self._failed)
        self._worker.finished.connect(self._worker_done)
        self._set_running(True)
        self.status.setText("Calculating…")
        self._worker.start()

    def stop(self):
        if self._worker is not None:
            self._worker.stop()

    def _set_running(self, running: bool):
        self.progress.setVisible(running)
        self.stop_btn.setEnabled(running)
        for btn in (self.evaluate_btn, self.exact_btn, self.sample_btn, self.clear_btn):
            btn.setEnabled(not running)

    def _finished(self, result: EquityResult):
        self._last_result = result
        self._show_result(result, final=True)

    def _failed(self, message: str):
        self.status.setText(message)
        QMessageBox.warning(self, "PokerEval", message)

    def _worker_done(self):
        self._worker.deleteLater()
        self._worker = None
        self._set_running(False)
        self._refresh_inputs()

    def _show_result(self, result: EquityResult, final: bool = False):
        for i, row in enumerate(self._active_rows):
            row.equity.setText(f"{result.equity(i):.2%}")
            row.win.setText(f"{result.win(i):.2%}")
            row.tie.setText(f"{result.tie(i):.2%}")
        method = "Exact" if result.exact else "Monte Carlo"
        state = " · running" if not final else "" if result.complete else " · stopped early"
        self.status.setText(f"{method} · {result.games:,} games · {result.elapsed:.1f} s{state}")
        self._show_details(result)

    def _show_details(self, result: EquityResult):
        if not result.games:
            return
        header = "".join(f"<th align='right'>&nbsp;P{r.index + 1}&nbsp;</th>" for r in self._active_rows)
        lines = []
        for cat in range(len(CATEGORY_NAMES) - 1, -1, -1):
            cells = "".join(
                f"<td align='right'>&nbsp;{result.hand_categories[i][cat] / result.games:.1%}&nbsp;</td>"
                for i in range(len(self._active_rows)))
            lines.append(f"<tr><td>{CATEGORY_NAMES[cat]}</td>{cells}</tr>")
        self.details.setText(f"<table><tr><th></th>{header}</tr>{''.join(lines)}</table>")

    # -- other actions -----------------------------------------------------
    def _clear_all(self):
        for row in self.rows:
            row.edit.clear()
            row.clear_results()
        self.board_edit.clear()
        self.dead_edit.clear()
        self.details.setText("")
        self._last_result = None
        self.status.setText("Enter at least two hands or ranges.")

    def _copy_results(self):
        result = self._last_result
        if result is None:
            return
        lines = [f"Board: {self.board_edit.text() or '-'}   Dead: {self.dead_edit.text() or '-'}",
                 f"{'Exact' if result.exact else 'Monte Carlo'}, {result.games:,} games", "",
                 f"{'':10}{'equity':>9}{'win':>9}{'tie':>9}   range"]
        for i, row in enumerate(self._active_rows):
            rng = format_range(parse_range(row.text()))
            lines.append(f"Player {row.index + 1:<3}{result.equity(i):>9.3%}{result.win(i):>9.3%}"
                         f"{result.tie(i):>9.3%}   {rng}")
        QGuiApplication.clipboard().setText("\n".join(lines))
        self.status.setText("Results copied to the clipboard.")

    # -- settings ----------------------------------------------------------
    def _load_settings(self):
        for row in self.rows:
            row.edit.setText(self._settings.value(f"player{row.index}", "", str))
        self.board_edit.setText(self._settings.value("board", "", str))
        self.dead_edit.setText(self._settings.value("dead", "", str))
        self.trials.setValue(int(self._settings.value("trials", 1_000_000)))

    def _save_settings(self):
        for row in self.rows:
            self._settings.setValue(f"player{row.index}", row.edit.text())
        self._settings.setValue("board", self.board_edit.text())
        self._settings.setValue("dead", self.dead_edit.text())
        self._settings.setValue("trials", self.trials.value())

    def closeEvent(self, event):
        self._save_settings()
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait(5000)
        super().closeEvent(event)


def main():
    """Main function to start the app."""
    app = QApplication(sys.argv)
    app.setStyleSheet(
        "QGroupBox {"
        "  border: 1px solid #bbb;"
        "  border-radius: 4px;"
        "  margin-top: 8px;"
        "  padding-top: 8px;"
        "  font-weight: bold;"
        "  color: #333;"
        "}"
        "QGroupBox::title {"
        "  subcontrol-origin: margin;"
        "  subcontrol-position: top left;"
        "  left: 8px;"
        "  padding: 0 4px;"
        "  background-color: palette(window);"
        "  color: #333;"
        "}"
    )
    window = PokerEvalGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
