#!/usr/bin/env python3

from pathlib import Path


TEX_PATH = Path("/home/zhangjiwei/pyfunc_test/paper/AAAA/Latex/v5-07-01/WE.tex")

RENAMES = [
    (
        Path("/home/zhangjiwei/pyfunc_test/paper/AAAA/Figures/8/workflow_compressed_compressed.jpg"),
        Path("/home/zhangjiwei/pyfunc_test/paper/AAAA/Figures/8/workflow_compressed.jpg"),
    ),
    (
        Path(
            "/home/zhangjiwei/pyfunc_test/test/sigsbee-1601-601-angle/hess_inv/"
            "angle_inv_tucker/inv_plot_sigsbee/run-w1-l2-hess_info_compute22/run-61/"
            "mig-ini-50-601-1601-n-colorbar-False_compressed_compressed.jpg"
        ),
        Path(
            "/home/zhangjiwei/pyfunc_test/test/sigsbee-1601-601-angle/hess_inv/"
            "angle_inv_tucker/inv_plot_sigsbee/run-w1-l2-hess_info_compute22/run-61/"
            "mig-ini-50-601-1601-n-colorbar-False_compressed.jpg"
        ),
    ),
]


def main() -> None:
    text = TEX_PATH.read_text(errors="ignore")
    for old, new in RENAMES:
        if old.exists() and not new.exists():
            old.rename(new)
        text = text.replace(str(old), str(new))
    TEX_PATH.write_text(text)
    for _, new in RENAMES:
        print(new, new.exists(), new.stat().st_size if new.exists() else "missing")


if __name__ == "__main__":
    main()
