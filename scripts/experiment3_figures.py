"""Render the three Experiment 3 figures locally, without a display server."""

from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

INK, MUTED, GRID = "#152C42", "#466075", "#E0E9EF"
TEAL, BLUE, ORANGE = "#00796C", "#335FAD", "#AF481D"
NAMES = [
    "Base",
    "QLoRA",
    "Base + MCP",
    "Base + RAG + MCP",
    "QLoRA + MCP",
    "QLoRA + RAG + MCP",
]
FILES = ("exp3_comparison.png", "exp3_iterations.png", "exp3_rhymes.png")


@lru_cache
def font(size, bold):
    for name in (
        ("arialbd.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("arial.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def label(draw, x, y, text, size=24, color=INK, bold=False, anchor="lm"):
    draw.text((x, y), str(text), font=font(size, bold), fill=color, anchor=anchor)


def canvas(index, title, caption, height):
    image = Image.new("RGB", (1600, height), "white")
    draw = ImageDraw.Draw(image)
    label(draw, 56, 46, f"LMUSIC    /    EXPERIMENT 3    /    0{index}", 20, TEAL, True)
    label(draw, 56, 105, title, 44, INK, True)
    label(draw, 56, 163, caption, 24, MUTED)
    draw.line((56, 202, 1544, 202), GRID, 2)
    return image, draw


def comparison(rows):
    image, d = canvas(
        1,
        "Formal accuracy across configurations",
        "Selected outputs at strict tolerance. Bars share a "
        "percentage scale. Higher is better.",
        810,
    )
    metrics = [
        ("Full pass", "full_pass_pct", BLUE),
        ("Syllables per line", "syllable_line_pct", TEAL),
        ("Rhyme per pair", "rhyme_pair_pct", ORANGE),
    ]
    scale = max(50, max(row[key] for row in rows for _, key, _ in metrics))
    for j, (title, key, color) in enumerate(metrics):
        x = 440 + j * 375
        label(d, x, 253, title, 26, INK, True)
        for i, row in enumerate(rows):
            y = 320 + i * 74
            if j == 0:
                label(d, 56, y, row["config"], 25, TEAL, True)
                label(d, 123, y, NAMES[i], 23)
            value = row[key]
            d.rectangle((x, y - 11, x + 245, y + 11), GRID)
            if value:
                d.rectangle((x, y - 11, x + 245 * value / scale, y + 11), color)
            label(d, x + 335, y, f"{value:.1f}%", 24, INK, True, "rm")
    label(
        d,
        56,
        763,
        f"Track width = {scale:g}%. Full pass covers all 50 prompts, "
        "including two without formal constraints.",
        22,
        MUTED,
    )
    return image


def iterations(rows):
    image, d = canvas(
        2,
        "Mean penalty by attempt",
        "Strict tolerance across 50 prompts per run. Lower is better. "
        "Early successes retain their last score.",
        730,
    )
    high = max(12, max(max(values) for values in rows.values()) + 0.5)
    low = max(0, min(min(values) for values in rows.values()) - 1)
    for i, (config, values) in enumerate(rows.items()):
        x = 56 + i * 380
        color = BLUE if i < 2 else TEAL
        label(d, x, 257, f"{config}   {NAMES[i + 2]}", 23, color, True)
        points = [
            (x + 32 + j * 88, 570 - 240 * (v - low) / (high - low))
            for j, v in enumerate(values)
        ]
        d.line((x, 582, x + 330, 582), GRID, 2)
        d.line(points, color, 5)
        for j, ((px, py), value) in enumerate(zip(points, values), 1):
            d.ellipse((px - 8, py - 8, px + 8, py + 8), color)
            label(d, px, py - 32, f"{value:.2f}", 23, INK, True, "mm")
            label(d, px, 613, str(j), 22, MUTED, anchor="mm")
    label(
        d,
        56,
        683,
        "All panels share one scale. The agent can return an earlier "
        "attempt with a lower penalty.",
        23,
        MUTED,
    )
    return image


def rhymes(counts):
    image, d = canvas(
        3,
        "Rhyme outcomes across all six runs",
        "Each evaluated pair counts once. An unresolved ending leaves "
        "the phonetic match unknown.",
        650,
    )
    parts = [
        ("Matched", counts["matched"], TEAL),
        ("Unresolved", counts["unresolved"], BLUE),
        ("Phonetic mismatch", counts["mismatch"], ORANGE),
    ]
    total = sum(n for _, n, _ in parts)
    x = 56
    for i, (title, n, color) in enumerate(parts):
        left = 56 + i * 500
        label(d, left, 277, title, 27, color, True)
        label(d, left, 348, f"{n}   /   {n / total:.2%}", 38, INK, True)
        right = x + 1488 * n / total
        d.rectangle((x, 415, right, 492), color)
        x = right
    label(
        d,
        56,
        560,
        f"{total} evaluated pairs across selected outputs. "
        f"{counts['wrong_length']} stanzas excluded for incompatible line counts.",
        23,
        MUTED,
    )
    return image


def save_figures(folder, final_rows, progress, counts):
    folder.mkdir(parents=True, exist_ok=True)
    for name, image in zip(
        FILES, (comparison(final_rows), iterations(progress), rhymes(counts))
    ):
        image.save(folder / name)
