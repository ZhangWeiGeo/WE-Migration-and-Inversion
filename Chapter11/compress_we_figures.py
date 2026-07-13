#!/usr/bin/env python3

from __future__ import annotations

import re
import shutil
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


def compressed_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_compressed{path.suffix}")


def compress_pdf(src: Path, dst: Path) -> None:
    attempts = [
        ("/ebook", "150"),
        ("/screen", "120"),
        ("/screen", "96"),
    ]
    best_tmp = None
    best_size = None
    for idx, (setting, resolution) in enumerate(attempts):
        tmp = dst.with_name(f"{dst.stem}.tmp{idx}{dst.suffix}")
        cmd = [
            "gs",
            "-sDEVICE=pdfwrite",
            "-dCompatibilityLevel=1.5",
            f"-dPDFSETTINGS={setting}",
            "-dNOPAUSE",
            "-dQUIET",
            "-dBATCH",
            "-dDetectDuplicateImages=true",
            "-dCompressFonts=true",
            "-dSubsetFonts=true",
            f"-dColorImageResolution={resolution}",
            f"-dGrayImageResolution={resolution}",
            f"-dMonoImageResolution={resolution}",
            f"-sOutputFile={tmp}",
            str(src),
        ]
        subprocess.run(cmd, check=True)
        size = tmp.stat().st_size
        if best_size is None or size < best_size:
            if best_tmp is not None and best_tmp.exists():
                best_tmp.unlink()
            best_tmp = tmp
            best_size = size
        else:
            tmp.unlink()

    if best_tmp is None:
        raise RuntimeError(f"failed to compress {src}")
    if best_size is not None and best_size < src.stat().st_size:
        best_tmp.replace(dst)
    else:
        best_tmp.unlink()
        shutil.copy2(src, dst)


def compress_raster(src: Path, dst: Path) -> None:
    with Image.open(src) as image:
        image.load()
        if image.mode in ("RGBA", "LA"):
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))
            background.alpha_composite(image.convert("RGBA"))
            image = background.convert("RGB")
        elif image.mode not in ("RGB", "L", "P"):
            image = image.convert("RGB")

        tmp = dst.with_name(f"{dst.stem}.tmp{dst.suffix}")
        if dst.suffix.lower() == ".png":
            if image.mode == "RGB":
                image = image.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
            image.save(tmp, optimize=True, compress_level=9)
        else:
            image.convert("RGB").save(tmp, quality=85, optimize=True, progressive=True)

    if tmp.stat().st_size < src.stat().st_size:
        tmp.replace(dst)
    else:
        tmp.unlink()
        shutil.copy2(src, dst)


def main() -> None:
    text = TEX_PATH.read_text(errors="ignore")
    pattern = re.compile(r"\\includegraphics(?:\s*\[[^\]]*\])?\s*\{([^}]+)\}")

    entries = []
    for match in pattern.finditer(text):
        raw = match.group(1).strip()
        path = resolve_include(raw)
        if path is None:
            continue
        size = path.stat().st_size
        if size > SIZE_LIMIT:
            entries.append((raw, path, size))

    replacements: dict[str, str] = {}
    report_lines = [
        f"TeX file: {TEX_PATH}",
        f"Compressed threshold: {human(SIZE_LIMIT)}",
        f"Figures over threshold: {len(entries)}",
        "",
    ]

    for raw, src, old_size in entries:
        dst = compressed_path(src)
        suffix = src.suffix.lower()
        if suffix == ".pdf":
            compress_pdf(src, dst)
        elif suffix in {".png", ".jpg", ".jpeg"}:
            compress_raster(src, dst)
        else:
            shutil.copy2(src, dst)

        new_size = dst.stat().st_size
        replacements[raw] = str(dst)
        ratio = 100.0 * new_size / old_size if old_size else 0.0
        report_lines.append(
            f"{human(old_size):>10} -> {human(new_size):>10} ({ratio:5.1f}%)  {src}  =>  {dst}"
        )

    new_text = text
    for raw, new_path in replacements.items():
        new_text = new_text.replace("{" + raw + "}", "{" + new_path + "}")

    backup = TEX_PATH.with_suffix(TEX_PATH.suffix + ".before_compressed_figures.bak")
    if not backup.exists():
        backup.write_text(text)
    TEX_PATH.write_text(new_text)

    report = Path("/home/zhangjiwei/pyfunc_test/paper/AAAA/code/Chapter11/WE_compressed_figures_report.txt")
    report.write_text("\n".join(report_lines) + "\n")
    print(report)
    for line in report_lines:
        print(line)


if __name__ == "__main__":
    main()
