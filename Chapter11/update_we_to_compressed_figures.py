#!/usr/bin/env python3

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from PIL import Image


TEX_PATH = Path("/home/zhangjiwei/pyfunc_test/paper/AAAA/Latex/v5-07-01/WE.tex")
SIZE_LIMIT = 1024 * 1024
IMAGE_EXTS = [".pdf", ".png", ".jpg", ".jpeg", ".eps"]


def human(n: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    value = float(n)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{n} B"


def resolve_include(raw: str) -> Path | None:
    path = Path(raw.replace("\\", "/").strip())
    if not path.is_absolute():
        path = (TEX_PATH.parent / path).resolve()
    candidates = [path]
    if path.suffix == "":
        candidates.extend(Path(str(path) + ext) for ext in IMAGE_EXTS)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def pdf_compressed_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_compressed{path.suffix}")


def png_compressed_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_compressed{path.suffix}")


def jpg_compressed_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_compressed.jpg")


def ensure_pdf_compressed(src: Path) -> Path:
    dst = pdf_compressed_path(src)
    if dst.exists():
        return dst
    subprocess.run(
        [
            "gs",
            "-sDEVICE=pdfwrite",
            "-dCompatibilityLevel=1.5",
            "-dPDFSETTINGS=/screen",
            "-dNOPAUSE",
            "-dQUIET",
            "-dBATCH",
            "-dDetectDuplicateImages=true",
            "-dCompressFonts=true",
            "-dSubsetFonts=true",
            "-dColorImageResolution=120",
            "-dGrayImageResolution=120",
            "-dMonoImageResolution=120",
            f"-sOutputFile={dst}",
            str(src),
        ],
        check=True,
    )
    return dst


def save_jpeg_under_limit(src: Path) -> Path:
    dst = jpg_compressed_path(src)
    with Image.open(src) as image:
        image.load()
        if image.mode in ("RGBA", "LA"):
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))
            background.alpha_composite(image.convert("RGBA"))
            image = background.convert("RGB")
        else:
            image = image.convert("RGB")

        candidates = []
        for max_width in [None, 3600, 3000, 2400]:
            work = image
            if max_width is not None and work.width > max_width:
                scale = max_width / work.width
                new_size = (max_width, max(1, int(round(work.height * scale))))
                work = work.resize(new_size, Image.Resampling.LANCZOS)
            for quality in [85, 80, 75, 70, 65]:
                tmp = dst.with_name(f"{dst.stem}.w{max_width or image.width}.q{quality}.tmp.jpg")
                work.save(tmp, quality=quality, optimize=True, progressive=True)
                candidates.append(tmp)

        best = min(candidates, key=lambda p: (p.stat().st_size > SIZE_LIMIT, p.stat().st_size))
        for candidate in candidates:
            if candidate == best:
                continue
            candidate.unlink()
        best.replace(dst)
    return dst


def choose_compressed(src: Path) -> Path:
    suffix = src.suffix.lower()
    if suffix == ".pdf":
        return ensure_pdf_compressed(src)
    if suffix == ".png":
        png_dst = png_compressed_path(src)
        if png_dst.exists() and png_dst.stat().st_size <= SIZE_LIMIT:
            return png_dst
        if png_dst.exists() and png_dst.stat().st_size < src.stat().st_size:
            # Use JPEG when the optimized PNG is still over 1 MB.
            return save_jpeg_under_limit(png_dst)
        return save_jpeg_under_limit(src)
    if suffix in {".jpg", ".jpeg"}:
        jpg_dst = jpg_compressed_path(src)
        if jpg_dst.exists():
            return jpg_dst
        return save_jpeg_under_limit(src)
    return src


def main() -> None:
    text = TEX_PATH.read_text(errors="ignore")
    pattern = re.compile(r"(\\includegraphics(?:\s*\[[^\]]*\])?\s*)\{([^}]+)\}")
    replacements = []

    for match in pattern.finditer(text):
        raw = match.group(2).strip()
        src = resolve_include(raw)
        if src is None or src.stat().st_size <= SIZE_LIMIT:
            continue
        dst = choose_compressed(src)
        replacements.append((match.start(2), match.end(2), raw, src, dst))

    new_text = text
    for start, end, raw, src, dst in reversed(replacements):
        new_text = new_text[:start] + str(dst) + new_text[end:]

    backup = TEX_PATH.with_suffix(TEX_PATH.suffix + ".before_compressed_figures.bak")
    if not backup.exists():
        backup.write_text(text)
    TEX_PATH.write_text(new_text)

    report = Path("/home/zhangjiwei/pyfunc_test/paper/AAAA/code/Chapter11/WE_compressed_figures_report.txt")
    lines = [
        f"TeX file: {TEX_PATH}",
        f"Updated includegraphics entries: {len(replacements)}",
        "",
    ]
    for _, _, _, src, dst in replacements:
        lines.append(
            f"{human(src.stat().st_size):>10} -> {human(dst.stat().st_size):>10}  {src}  =>  {dst}"
        )
    report.write_text("\n".join(lines) + "\n")
    print(report)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
