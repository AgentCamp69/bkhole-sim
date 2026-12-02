"""Small, reusable widgets for the SINGULARITY control deck."""

from __future__ import annotations

import math
from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from . import theme


class GlassPanel(QFrame):
    """A rounded, translucent panel with an optional title row."""

    def __init__(self, title: str = "", kicker: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("glass")
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(16, 13, 16, 15)
        self._outer.setSpacing(10)

        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("panelTitle")
        self.kicker_label = QLabel(kicker.upper())
        self.kicker_label.setObjectName("kicker")
        self._toggle: QPushButton | None = None
        self._body: QWidget | None = None
        self._build_header()

    def _build_header(self) -> None:
        if self.kicker_label.text():
            self.header.addWidget(self.kicker_label)
        if self.title_label.text():
            self.header.addWidget(self.title_label)
        self.header.addStretch(1)
        self._outer.addLayout(self.header)

    def enable_collapse(self) -> None:
        if self._toggle is not None:
            return
        self._toggle = QPushButton("–")
        self._toggle.setObjectName("icon")
        self._toggle.setFixedSize(24, 22)
        self._toggle.setToolTip("Collapse panel")
        self._toggle.clicked.connect(self.toggle)
        self.header.addWidget(self._toggle)

    def body(self) -> QVBoxLayout:
        if self._body is None:
            self._body = QWidget()
            self._body_layout = QVBoxLayout(self._body)
            self._body_layout.setContentsMargins(0, 0, 0, 0)
            self._body_layout.setSpacing(9)
            self._outer.addWidget(self._body)
        return self._body_layout

    def add(self, widget: QWidget) -> None:
        self.body().addWidget(widget)

    def toggle(self) -> None:
        if self._body is None:
            return
        visible = not self._body.isVisible()
        self._body.setVisible(visible)
        if self._toggle is not None:
            self._toggle.setText("–" if visible else "+")
            self._toggle.setToolTip("Collapse panel" if visible else "Expand panel")
        self.updateGeometry()


class Divider(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("hairline")
        self.setFixedHeight(1)


class ParamSlider(QWidget):
    """Label + slider + live value.  Supports logarithmic ranges for mass."""

    valueChanged = Signal(float)

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        value: float,
        *,
        decimals: int = 2,
        suffix: str = "",
        log: bool = False,
        formatter: Callable[[float], str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = float(minimum)
        self._max = float(maximum)
        self._log = bool(log)
        self._decimals = decimals
        self._suffix = suffix
        self._formatter = formatter
        self._value = float(value)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(6)
        self.name = QLabel(label)
        self.name.setObjectName("muted")
        self.readout = QLabel()
        self.readout.setObjectName("value")
        self.readout.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        head.addWidget(self.name)
        head.addStretch(1)
        head.addWidget(self.readout)
        outer.addLayout(head)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(25)
        outer.addWidget(self.slider)
        self.slider.valueChanged.connect(self._from_slider)
        self.set_value(value, emit=False)

    # -- conversion -------------------------------------------------------

    def _from_pos(self, pos: int) -> float:
        t = pos / 1000.0
        if self._log:
            return math.exp(math.log(self._min) + t * (math.log(self._max) - math.log(self._min)))
        return self._min + t * (self._max - self._min)

    def _to_pos(self, value: float) -> int:
        value = min(max(value, self._min), self._max)
        if self._log:
            t = (math.log(value) - math.log(self._min)) / (math.log(self._max) - math.log(self._min))
        else:
            t = (value - self._min) / (self._max - self._min)
        return int(round(t * 1000))

    def _text(self, value: float) -> str:
        if self._formatter is not None:
            return self._formatter(value)
        if self._log and self._max >= 1e4:
            if value >= 1e9:
                text = f"{value / 1e9:.2f}B"
            elif value >= 1e6:
                text = f"{value / 1e6:.2f}M"
            elif value >= 1e3:
                text = f"{value / 1e3:.1f}k"
            else:
                text = f"{value:.0f}"
        else:
            text = f"{value:.{self._decimals}f}"
        return f"{text}{self._suffix}"

    # -- public API -------------------------------------------------------

    def value(self) -> float:
        return self._value

    def set_value(self, value: float, emit: bool = False) -> None:
        value = min(max(float(value), self._min), self._max)
        self._value = value
        self.slider.blockSignals(True)
        self.slider.setValue(self._to_pos(value))
        self.slider.blockSignals(False)
        self.readout.setText(self._text(value))
        if emit:
            self.valueChanged.emit(value)

    def _from_slider(self, pos: int) -> None:
        value = self._from_pos(pos)
        if not self._log:
            step = 10 ** (-self._decimals)
            value = round(value / step) * step
        self._value = value
        self.readout.setText(self._text(value))
        self.valueChanged.emit(value)


class Segmented(QWidget):
    """A compact exclusive button group."""

    changed = Signal(str)

    def __init__(
        self,
        options: list[tuple[str, str]],
        current: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self._keys: dict[QPushButton, str] = {}
        for key, label in options:
            button = QPushButton(label)
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            if key == current:
                button.setChecked(True)
            self.group.addButton(button)
            self._keys[button] = key
            row.addWidget(button)
        self.group.buttonClicked.connect(self._clicked)

    def _clicked(self, button: QPushButton) -> None:
        self.changed.emit(self._keys[button])

    def set_current(self, key: str) -> None:
        for button, value in self._keys.items():
            button.setChecked(value == key)


class InfoRow(QWidget):
    def __init__(self, label: str, value: str = "—", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.name = QLabel(label)
        self.name.setObjectName("monoMuted")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("mono")
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self.name)
        row.addStretch(1)
        row.addWidget(self.value_label)

    def set_value(self, text: str, colour: str | None = None) -> None:
        self.value_label.setText(text)
        if colour:
            self.value_label.setStyleSheet(f"color: {colour};")


class Toast(QLabel):
    """A transient message pinned near the top of the stage."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("glass")
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            f"background: rgba(10,14,21,0.94); border: 1px solid {theme.BORDER_STRONG};"
            f"border-radius: 10px; padding: 9px 16px; color: {theme.TEXT};"
            f"font-family: '{theme.FONT_MONO}'; font-size: 11px;"
        )
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_message(self, text: str, msec: int = 2800) -> None:
        self.setText(text)
        self.adjustSize()
        self._reposition()
        self.show()
        self.raise_()
        self._timer.start(msec)

    def _reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        x = max(12, (parent.width() - self.width()) // 2)
        self.move(x, 84)


def field_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("kicker")
    return label


def hint_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("monoMuted")
    label.setWordWrap(True)
    return label
