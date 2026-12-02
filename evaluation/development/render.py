"""Draw native text and page images from the same layout in PDF points."""

from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image, ImageFilter


WIDTH, HEIGHT, DPI = 612, 792, 144
FONT_DIR = Path(mpl.get_data_path()) / "fonts" / "ttf"
FONTS = {"sans": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf", "serif": "DejaVuSerif.ttf"}
INK, ACCENT, MUTED = "#202a2d", "#244c52", "#46575a"


def figure():
    return Figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=DPI, facecolor="white")


class PageDrawing:
    def __init__(self, page):
        self.fig = figure()
        self.canvas = FigureCanvasAgg(self.fig)
        self.renderer = self.canvas.get_renderer()
        self.blocks = iter(page["blocks"])
        self.page_id = page["page_id"]

    def take(self, key):
        block = next(self.blocks, None)
        if block is None or block["block_id"] != key:
            raise ValueError(f"Unexpected reading order at {self.page_id} / {key}")
        return block

    def rule(self, x1, y1, x2, y2, color="#aebbbb", weight=0.7):
        self.fig.add_artist(Line2D([x1 / WIDTH, x2 / WIDTH], [1-y1 / HEIGHT, 1-y2 / HEIGHT],
                                   transform=self.fig.transFigure, linewidth=weight, color=color))

    def shade(self, x, y, width, height):
        self.fig.add_artist(Rectangle((x / WIDTH, 1-(y+height) / HEIGHT), width / WIDTH,
                                      height / HEIGHT, transform=self.fig.transFigure,
                                      facecolor="#e7eeee", edgecolor="none"))

    def lines(self, text, x, y, width, size=12, font="sans", color=INK):
        prop = FontProperties(fname=str(FONT_DIR / FONTS[font]), size=size)
        # Preserve authored spaces. Wrap only at an existing word boundary.
        line = ""
        for word in text.split(" "):
            candidate = line + " " + word if line else word
            pixels = self.renderer.get_text_width_height_descent(candidate, prop, False)[0]
            if pixels * 72 / DPI > width:
                if not line:
                    raise ValueError(f"Unbreakable text at {self.page_id}: {word}")
                y = self.put(line, x, y, prop, color)
                word_width = self.renderer.get_text_width_height_descent(word, prop, False)[0]
                if word_width * 72 / DPI > width:
                    raise ValueError(f"Unbreakable text at {self.page_id}: {word}")
                line = word
            else:
                line = candidate
        return self.put(line, x, y, prop, color)

    def put(self, text, x, y, prop, color):
        bottom = y + prop.get_size_in_points() * 1.55
        if bottom >= HEIGHT - 20:
            raise ValueError(f"Text exceeds page height on {self.page_id}")
        self.fig.text(x / WIDTH, 1-y / HEIGHT, text, va="top", color=color,
                      fontproperties=prop, parse_math=False)
        return bottom

    def block(self, key, x, y, width, **style):
        return self.lines(self.take(key)["text"], x, y, width, **style)

    def header(self):
        self.rule(48, 49, 564, 49, ACCENT, 2)
        self.block("issuer", 48, 64, 516, size=13, font="bold", color=ACCENT)
        self.block("title", 48, 105, 516, size=28, font="serif")
        self.block("edition", 49, 161, 510, size=11, color=MUTED)
        self.rule(48, 191, 564, 191)

    def footer(self):
        self.rule(48, 733, 564, 733)
        self.block("folio", 48, 745, 510, size=9, color=MUTED)
        if next(self.blocks, None) is not None:
            raise ValueError(f"Source block omitted on {self.page_id}")


def draw_page(reference, page):
    d = PageDrawing(page)
    d.header()
    body = page["blocks"][3:-1]
    y = 224
    layout, template = reference["layout_family"], reference["template_id"]
    if layout == "single_column_prose":
        for b in body:
            y = d.block(b["block_id"], 48, y, 482, size=13, font="serif") + 19
    elif layout == "labeled_fields":
        for b in body[:-1]:
            label, value = d.take(b["block_id"])["cells"]
            if template == "intake_form":
                d.lines(label, 57, y, 175, size=11, font="bold", color=ACCENT)
                y = d.lines(value, 250, y-2, 304, size=14) + 16
            else:
                y = d.lines(label, 57, y, 475, size=10, font="bold", color=ACCENT) + 1
                y = d.lines(value, 57, y, 475, size=13) + 7
            d.rule(48, y, 564, y)
            y += 17
        y = d.block("note", 48, y+17, 477, size=11, font="serif")
    elif layout == "multi_column_text":
        if template == "workshop_digest":
            y = d.block("lead", 48, y, 510, size=14, font="serif") + 25
        column_top = y
        d.rule(306, y, 306, 652)
        for side, x in [("left", 48), ("right", 326)]:
            y = column_top
            for b in body:
                if b["block_id"].startswith(side):
                    heading = b["block_id"].endswith("title")
                    y = d.block(b["block_id"], x, y, 236, size=15 if heading else 11.5,
                                font="bold" if heading else "serif") + 13
            if y >= 720:
                raise ValueError(f"Column overlaps footer on {d.page_id}")
    else:
        y = d.block("lead", 48, y, 509, size=12, font="serif") + 25
        widths = [112, 182, 86, 136] if template == "dispatch_register" else [174, 126, 120, 96]
        for b in body[1:-1]:
            heading = b["block_id"] == "table_header"
            if heading:
                d.shade(48, y-8, 516, 34)
            x = 48
            for value, width in zip(d.take(b["block_id"])["cells"], widths, strict=True):
                bottom = d.lines(value, x+8, y, width-14, size=11,
                                 font="bold" if heading else "sans")
                if bottom > y + 25:
                    raise ValueError(f"Table cell exceeds its row on {d.page_id}")
                x += width
            y += 34
            d.rule(48, y-8, 564, y-8)
        y = d.block("note", 48, y+19, 480, size=11, font="serif")
    if y >= 733:
        raise ValueError(f"Body overlaps footer on {d.page_id}")
    d.footer()
    return d


def write_variants(directory, reference, profiles):
    metadata = {"Title": reference["visible_document_id"], "Creator": "Development corpus generator",
                "CreationDate": datetime(2000, 1, 1, tzinfo=timezone.utc)}
    with PdfPages(directory / "native.pdf", metadata=metadata) as native, \
         PdfPages(directory / "scanned.pdf", metadata=metadata) as scanned:
        for page, profile in zip(reference["pages"], profiles, strict=True):
            drawing = draw_page(reference, page)
            native.savefig(drawing.fig)
            drawing.canvas.draw()
            img = Image.frombuffer("RGBA", drawing.canvas.get_width_height(),
                                   drawing.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("L")
            if profile["rotation_degrees"]:
                img = img.rotate(profile["rotation_degrees"], Image.Resampling.BILINEAR, fillcolor=255)
                img = img.filter(ImageFilter.GaussianBlur(profile["blur_radius_px"]))
            img.save(directory / f"{page['page_id']}.png", dpi=(DPI, DPI))
            scan = figure()
            ax = scan.add_axes([0, 0, 1, 1])
            ax.set_axis_off()
            ax.imshow(img.convert("RGB"), interpolation="none", aspect="auto")
            scanned.savefig(scan)
