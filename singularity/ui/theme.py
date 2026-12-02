"""Visual language for the SINGULARITY interface.

Everything is drawn with Qt widgets over the live GL viewport.  The palette is
deliberately restrained: near-black glass, warm accretion-amber accents and a
single cool cyan for scientific overlays.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette

ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"

BG = "#05070a"
PANEL = "rgba(10, 14, 21, 0.86)"
PANEL_SOLID = "#0a0e15"
BORDER = "rgba(255, 255, 255, 0.085)"
BORDER_STRONG = "rgba(255, 255, 255, 0.16)"
TEXT = "#e9eef7"
MUTED = "#8b95a8"
DIM = "#5f6878"
AMBER = "#f4a45f"
AMBER_HOT = "#ffd6a3"
CYAN = "#72d6ff"
RED = "#ff7a6b"
GREEN = "#9fe3a8"

FONT_UI = "Inter"
FONT_MONO = "JetBrains Mono"


def install_fonts() -> None:
    for path in sorted(ASSET_DIR.glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(path))


def install(app) -> None:
    install_fonts()
    app.setFont(QFont(FONT_UI, 10))
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(BG))
    palette.setColor(QPalette.WindowText, QColor(TEXT))
    palette.setColor(QPalette.Base, QColor(PANEL_SOLID))
    palette.setColor(QPalette.AlternateBase, QColor("#0e141d"))
    palette.setColor(QPalette.Text, QColor(TEXT))
    palette.setColor(QPalette.Button, QColor("#121925"))
    palette.setColor(QPalette.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.Highlight, QColor("#3a2a18"))
    palette.setColor(QPalette.HighlightedText, QColor(AMBER_HOT))
    palette.setColor(QPalette.ToolTipBase, QColor(PANEL_SOLID))
    palette.setColor(QPalette.ToolTipText, QColor(TEXT))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)


STYLESHEET = f"""
QWidget {{
    color: {TEXT};
    font-family: "{FONT_UI}";
    font-size: 13px;
}}
QToolTip {{
    background: {PANEL_SOLID};
    color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    padding: 6px 8px;
}}
QFrame#glass {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 14px;
}}
QFrame#hairline {{
    background: {BORDER};
    max-height: 1px;
    border: none;
}}
QLabel#kicker {{
    color: {AMBER};
    font-family: "{FONT_MONO}";
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 600;
}}
QLabel#title {{
    color: {TEXT};
    font-size: 26px;
    font-weight: 700;
    letter-spacing: 7px;
}}
QLabel#subtitle {{
    color: {MUTED};
    font-family: "{FONT_MONO}";
    font-size: 10px;
    letter-spacing: 1px;
}}
QLabel#panelTitle {{
    color: {TEXT};
    font-size: 14px;
    font-weight: 600;
}}
QLabel#muted {{
    color: {MUTED};
    font-size: 11px;
}}
QLabel#mono {{
    color: {TEXT};
    font-family: "{FONT_MONO}";
    font-size: 11px;
}}
QLabel#monoMuted {{
    color: {MUTED};
    font-family: "{FONT_MONO}";
    font-size: 10px;
}}
QLabel#value {{
    color: {AMBER_HOT};
    font-family: "{FONT_MONO}";
    font-size: 11px;
}}
QComboBox {{
    background: #101620;
    border: 1px solid {BORDER_STRONG};
    border-radius: 8px;
    padding: 6px 10px;
    min-height: 18px;
    color: {TEXT};
}}
QComboBox:hover {{
    border-color: rgba(244, 164, 95, 0.55);
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox::down-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {MUTED};
    margin-right: 8px;
}}
QComboBox QAbstractItemView {{
    background: #101620;
    border: 1px solid {BORDER_STRONG};
    border-radius: 8px;
    padding: 4px;
    selection-background-color: #2c2115;
    selection-color: {AMBER_HOT};
    outline: none;
}}
QSlider::groove:horizontal {{
    height: 3px;
    background: #262e3c;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #b56d35, stop:1 {AMBER});
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {AMBER_HOT};
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 6px;
}}
QSlider::handle:horizontal:hover {{
    background: #ffffff;
}}
QPushButton {{
    background: #121925;
    border: 1px solid {BORDER_STRONG};
    border-radius: 8px;
    padding: 6px 11px;
    color: {TEXT};
}}
QPushButton:hover {{
    background: #1a2230;
    border-color: rgba(255, 255, 255, 0.28);
}}
QPushButton:pressed {{
    background: #0c1119;
}}
QPushButton:checked {{
    background: #2c2115;
    border-color: rgba(244, 164, 95, 0.7);
    color: {AMBER_HOT};
}}
QPushButton#primary {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #d98c47, stop:1 {AMBER});
    color: #1a1208;
    font-weight: 700;
    border: none;
}}
QPushButton#primary:hover {{
    background: {AMBER_HOT};
}}
QPushButton#icon {{
    padding: 5px 8px;
    font-family: "{FONT_MONO}";
    font-size: 12px;
}}
QCheckBox {{
    color: {TEXT};
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 4px;
    border: 1px solid {BORDER_STRONG};
    background: #101620;
}}
QCheckBox::indicator:checked {{
    background: {AMBER};
    border-color: {AMBER};
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: rgba(255, 255, 255, 0.16);
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
}}
"""
