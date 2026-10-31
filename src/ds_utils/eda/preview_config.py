from enum import Enum

class Alignment(Enum):
    """Text alignment options for EDA presentation utilities."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"

class Color(Enum):
    """Color palette used by EDA presentation utilities."""

    BLACK = "#000000"
    WHITE = "#ffffff"
    ORANGE = "#e64a19"
    BLUE = "#1976d2"
    PURPLE = "#7b1fa2"
    YELLOW = "#fbc02d"
    GREEN = "#2e7d32"
    RED = "#d32f2f"
    GRAY = "#4e4e4e"

class HTMLStyle:
    """Default visual configuration for HTML functions."""

    HEADER_FONT_SIZE = "18px"
    TEXT_FONT_SIZE = "14px"

    CONTENT_MARGIN_TOP = "14px"
    CONTENT_LIST_MARGIN_TOP = "0px" # Como se delega la presentación ya se usa el margin top de print_html_section
    CONTENT_DICT_MARGIN_TOP = "0px" # Como se delega la presentación ya se usa el margin top de print_html_section

    FOOTER_MARGIN_TOP = "20px"


# Canonical configuration shared by all preview-related utilities.
HTML_STYLE = HTMLStyle()