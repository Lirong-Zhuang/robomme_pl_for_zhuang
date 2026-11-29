"""Color hints accepted by the point-guided segmenter."""

RGB_PROTOTYPES = {
    "red": (220, 45, 45),
    "green": (45, 180, 70),
    "blue": (45, 90, 220),
    "yellow": (235, 210, 40),
    "orange": (235, 130, 35),
    "purple": (145, 65, 190),
    "cyan": (40, 190, 200),
    "magenta": (210, 55, 175),
    "white": (235, 235, 235),
    "black": (25, 25, 25),
}

_COLOR_ALIASES = {
    "红": "red",
    "红色": "red",
    "绿": "green",
    "绿色": "green",
    "蓝": "blue",
    "蓝色": "blue",
    "黄": "yellow",
    "黄色": "yellow",
    "橙": "orange",
    "橙色": "orange",
    "紫": "purple",
    "紫色": "purple",
    "青": "cyan",
    "青色": "cyan",
    "白": "white",
    "白色": "white",
    "黑": "black",
    "黑色": "black",
}


def normalize_color_hint(value: str) -> str:
    requested = value.strip().lower()
    return _COLOR_ALIASES.get(requested, requested)
