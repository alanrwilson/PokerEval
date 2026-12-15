#!/usr/bin/env python3
"""
PokerEval widgets
Reusable hand-range and card widgets (PySide6, no engine code beyond card/range helpers)
"""

from typing import Iterable, List, Optional, Set

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget
)

from hand_ranges import (
    ALL_CLASSES, cell_of, class_at, class_fraction, combos_of, describe, format_range,
    parse_range, percent_of, top_percent,
)
from poker_engine import RANKS, Combo, card_str

SELECTED_COLOR = QColor("#2f6fd6")
PAIR_COLOR = QColor("#e4e9f2")
SUITED_COLOR = QColor("#f2f2e4")
OFFSUIT_COLOR = QColor("#f4f4f4")
SUIT_COLORS = {0: "#2a8a3a", 1: "#2f6fd6", 2: "#d64545", 3: "#222222"}   # c d h s
SUIT_SYMBOLS = "♣♦♥♠"
ERROR_STYLE = "QLineEdit { border: 1px solid #d64545; background-color: #fff3f3; }"


def card_label(card: int) -> str:
    return RANKS[card // 4] + SUIT_SYMBOLS[card % 4]


# ---------------------------------------------------------------------------
# 13x13 hand grid
# ---------------------------------------------------------------------------

class HandGrid(QWidget):
    """Clickable 13x13 starting-hand grid.

    Click or drag to toggle hands.  Alt+click adds the hand and every better hand of
    the same kind (pairs above it, or higher kickers with the same top card).
    Ctrl+click applies to both the suited and offsuit versions.  Shift+click only adds.
    """

    rangeChanged = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._combos: Set[Combo] = set()
        self._drag_select: Optional[bool] = None
        self._dragged: Set[str] = set()
        self.setMinimumSize(13 * 34, 13 * 26)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(False)

    # -- state -------------------------------------------------------------
    def combos(self) -> Set[Combo]:
        return set(self._combos)

    def set_combos(self, combos: Iterable[Combo]):
        self._combos = set(combos)
        self.update()
        self.rangeChanged.emit()

    # -- geometry ----------------------------------------------------------
    def _cell_rect(self, row: int, col: int) -> QRectF:
        w, h = self.width() / 13, self.height() / 13
        return QRectF(col * w, row * h, w, h)

    def _cell_at(self, pos) -> Optional[str]:
        col = int(pos.x() // (self.width() / 13))
        row = int(pos.y() // (self.height() / 13))
        if 0 <= row < 13 and 0 <= col < 13:
            return class_at(row, col)
        return None

    # -- painting ----------------------------------------------------------
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, min(self.width() / 13, self.height() / 13) * 0.32))
        p.setFont(font)
        for row in range(13):
            for col in range(13):
                cls = class_at(row, col)
                rect = self._cell_rect(row, col)
                base = PAIR_COLOR if row == col else SUITED_COLOR if row < col else OFFSUIT_COLOR
                frac = class_fraction(self._combos, cls)
                p.fillRect(rect, base)
                if frac > 0:
                    # Partially selected classes fill from the bottom.
                    filled = QRectF(rect.left(), rect.bottom() - rect.height() * frac,
                                    rect.width(), rect.height() * frac)
                    p.fillRect(filled, SELECTED_COLOR)
                p.setPen(QPen(QColor("#c8c8c8")))
                p.drawRect(rect.adjusted(0, 0, -1, -1))
                p.setPen(QColor("white") if frac >= 0.5 else QColor("#333"))
                p.drawText(rect, Qt.AlignCenter, cls)

    # -- mouse -------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent):
        cls = self._cell_at(event.position())
        if cls is None or event.button() != Qt.LeftButton:
            return
        mods = event.modifiers()
        targets = self._expand(cls, mods)
        if mods & Qt.ShiftModifier or mods & Qt.AltModifier:
            select = True
        else:
            select = class_fraction(self._combos, cls) < 1.0
        self._drag_select = select
        self._dragged = set(targets)
        self._apply(targets, select)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._drag_select is None:
            return
        cls = self._cell_at(event.position())
        if cls is None or cls in self._dragged:
            return
        self._dragged.add(cls)
        self._apply([cls], self._drag_select)

    def mouseReleaseEvent(self, event: QMouseEvent):
        self._drag_select = None
        self._dragged = set()

    def _expand(self, cls: str, mods) -> List[str]:
        classes = [cls]
        if mods & Qt.ControlModifier and len(cls) == 3:
            classes.append(cls[:2] + ("o" if cls[2] == "s" else "s"))
        if mods & Qt.AltModifier:
            better = []
            for c in classes:
                row, col = cell_of(c)
                if row == col:                               # pairs at or above
                    better += [class_at(i, i) for i in range(row + 1)]
                elif row < col:                              # suited: same row, toward diagonal
                    better += [class_at(row, j) for j in range(row + 1, col + 1)]
                else:                                        # offsuit: same column
                    better += [class_at(i, col) for i in range(col + 1, row + 1)]
            classes = better
        return classes

    def _apply(self, classes: Iterable[str], select: bool):
        combos = combos_of(classes)
        if select:
            self._combos |= combos
        else:
            self._combos -= combos
        self.update()
        self.rangeChanged.emit()


# ---------------------------------------------------------------------------
# Range editor dialog
# ---------------------------------------------------------------------------

class RangeDialog(QDialog):
    """Edit one player's range with the grid, text, or a top-X% slider."""

    def __init__(self, title: str, text: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self._syncing = False

        self.grid = HandGrid()
        self.text_edit = QLineEdit()
        self.text_edit.setPlaceholderText("e.g. TT+, AQs+, AKo, KhQh, 15%")
        self.summary = QLabel()

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)                      # tenths of a percent
        self.percent = QDoubleSpinBox()
        self.percent.setRange(0, 100)
        self.percent.setDecimals(1)
        self.percent.setSuffix(" %")

        buttons = QHBoxLayout()
        for label, slot in (("Any pair", lambda: self._add("22+")),
                            ("Any suited", self._add_suited),
                            ("Any ace", lambda: self._add("AA, A2+")),
                            ("Random", lambda: self.grid.set_combos(parse_range("random"))),
                            ("Clear", lambda: self.grid.set_combos(set()))):
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            buttons.addWidget(btn)

        pct_row = QHBoxLayout()
        pct_row.addWidget(QLabel("Top hands:"))
        pct_row.addWidget(self.slider, 1)
        pct_row.addWidget(self.percent)

        help_label = QLabel("Click or drag to toggle · Alt+click adds better hands · "
                            "Ctrl+click both suited and offsuit · Shift+click only adds")
        help_label.setStyleSheet("color: #666;")

        ok_cancel = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_cancel.accepted.connect(self.accept)
        ok_cancel.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self.grid, 1)
        layout.addWidget(help_label)
        layout.addLayout(buttons)
        layout.addLayout(pct_row)
        layout.addWidget(self.text_edit)
        layout.addWidget(self.summary)
        layout.addWidget(ok_cancel)

        self.grid.rangeChanged.connect(self._grid_changed)
        self.text_edit.textEdited.connect(self._text_edited)
        self.slider.valueChanged.connect(lambda v: self._percent_changed(v / 10))
        self.percent.valueChanged.connect(self._percent_changed)

        try:
            self.grid.set_combos(parse_range(text) if text.strip() else set())
        except ValueError:
            self.text_edit.setText(text)
            self._text_edited(text)
        self.resize(560, 620)

    def range_text(self) -> str:
        return format_range(self.grid.combos()) if self.grid.combos() else ""

    def _add(self, text: str):
        self.grid.set_combos(self.grid.combos() | parse_range(text))

    def _add_suited(self):
        self.grid.set_combos(self.grid.combos() | combos_of(c for c in ALL_CLASSES if c.endswith("s")))

    def _grid_changed(self):
        combos = self.grid.combos()
        self.summary.setText(describe(combos))
        if self._syncing:
            return
        self._syncing = True
        self.text_edit.setText(format_range(combos) if combos else "")
        self.text_edit.setStyleSheet("")
        self._set_percent_widgets(percent_of(combos))
        self._syncing = False

    def _text_edited(self, text: str):
        try:
            combos = parse_range(text)
        except ValueError as e:
            self.text_edit.setStyleSheet(ERROR_STYLE)
            self.summary.setText(str(e))
            return
        self.text_edit.setStyleSheet("")
        self._syncing = True
        self.grid.set_combos(combos)
        self._set_percent_widgets(percent_of(combos))
        self._syncing = False

    def _percent_changed(self, value: float):
        if self._syncing:
            return
        self._syncing = True
        self._set_percent_widgets(value)
        self.grid.set_combos(top_percent(value))
        self.text_edit.setText(format_range(self.grid.combos()))
        self.text_edit.setStyleSheet("")
        self._syncing = False

    def _set_percent_widgets(self, value: float):
        self.slider.blockSignals(True)
        self.percent.blockSignals(True)
        self.slider.setValue(round(value * 10))
        self.percent.setValue(value)
        self.slider.blockSignals(False)
        self.percent.blockSignals(False)


# ---------------------------------------------------------------------------
# Card picker dialog
# ---------------------------------------------------------------------------

class CardPickerDialog(QDialog):
    """Pick up to `max_cards` cards from a 4 x 13 deck. Cards in `unavailable` are disabled."""

    def __init__(self, title: str, selected: Iterable[int], max_cards: Optional[int],
                 unavailable: Iterable[int] = (), parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self._max = max_cards
        self._buttons = {}
        self._unavailable = set(unavailable)
        self.status = QLabel()

        grid = QGridLayout()
        grid.setSpacing(3)
        for suit in range(4):
            for col, rank in enumerate(range(12, -1, -1)):
                card = rank * 4 + suit
                btn = QPushButton(card_label(card))
                btn.setCheckable(True)
                btn.setFixedSize(40, 34)
                btn.setToolTip(card_str(card))
                btn.setStyleSheet(
                    f"QPushButton {{ color: {SUIT_COLORS[suit]}; font-size: 13px; }}"
                    f"QPushButton:checked {{ background-color: {SUIT_COLORS[suit]}; color: white; }}")
                btn.toggled.connect(self._toggled)
                grid.addWidget(btn, suit, col)
                self._buttons[card] = btn
        for card in selected:
            if card in self._buttons:
                self._buttons[card].setChecked(True)

        clear = QPushButton("Clear")
        clear.clicked.connect(lambda: [b.setChecked(False) for b in self._buttons.values()])
        ok_cancel = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_cancel.accepted.connect(self.accept)
        ok_cancel.rejected.connect(self.reject)

        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        bottom.addWidget(clear)
        bottom.addWidget(ok_cancel)

        layout = QVBoxLayout(self)
        layout.addLayout(grid)
        layout.addLayout(bottom)
        self._toggled()

    def cards(self) -> List[int]:
        return [c for c, b in self._buttons.items() if b.isChecked()]

    def _toggled(self, _checked: bool = False):
        count = len(self.cards())
        full = self._max is not None and count >= self._max
        for card, btn in self._buttons.items():
            btn.setEnabled(btn.isChecked() or (not full and card not in self._unavailable))
        self.status.setText(f"{count} card(s)" + (f" of {self._max}" if self._max else ""))
