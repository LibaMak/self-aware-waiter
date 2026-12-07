"""PyInstaller build script for standalone SelfAwareWaiter executable.

Usage:
  python build_exe.py            # Build single-file dist/SelfAwareWaiter.exe
  python build_exe.py --onedir   # Build folder-based dist/SelfAwareWaiter/
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent


def ensure_icon() -> Tuple[Path, Path]:
    """Generate a clean procedural restaurant/waiter icon (.png + multi-size .ico)."""
    assets_dir = PROJECT_ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    png_path = assets_dir / "icon.png"
    ico_path = assets_dir / "icon.ico"

    if ico_path.exists() and png_path.exists():
        return ico_path, png_path

    from PIL import Image, ImageDraw

    size = 256
    img = Image.new("RGBA", (size, size), (23, 30, 38, 255))
    draw = ImageDraw.Draw(img)

    # Outer teal ring
    draw.ellipse([14, 14, size - 14, size - 14], fill=(31, 41, 51, 255), outline=(61, 214, 181, 255), width=12)
    # Serving cloche / plate
    draw.arc([58, 74, 198, 194], start=180, end=360, fill=(236, 242, 248, 255), width=12)
    draw.pieslice([62, 78, 194, 192], start=180, end=360, fill=(236, 242, 248, 255))
    # Cloche top knob
    draw.ellipse([116, 56, 140, 80], fill=(245, 180, 84, 255))
    # Serving tray base
    draw.rounded_rectangle([42, 148, 214, 168], radius=9, fill=(61, 214, 181, 255))
    # Pizza slice accent on lower tray badge
    draw.ellipse([104, 178, 152, 226], fill=(245, 180, 84, 255), outline=(255, 107, 107, 255), width=4)

    img.save(png_path)
    img.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"[Build] Generated icon: {ico_path} & {png_path}")
    return ico_path, png_path


def ensure_weights_npz() -> Path:
    weights_path = PROJECT_ROOT / "ml" / "checkpoints" / "weights.npz"
    if not weights_path.exists():
        print("[Build] weights.npz missing; running tools/export_weights.py...")
        subprocess.run([sys.executable, str(PROJECT_ROOT / "tools" / "export_weights.py")], check=True)
    return weights_path


def build(onedir: bool = False) -> Path:
    ico_path, _ = ensure_icon()
    weights_path = ensure_weights_npz()

    sep = os.pathsep
    assets_src = str(PROJECT_ROOT / "assets")
    weights_src = str(weights_path)

    excludes = [
        "torch",
        "torchvision",
        "torchaudio",
        "matplotlib",
        "pytest",
        "tkinter",
        "scipy",
        "sklearn",
        "pandas",
        "PIL",
        "cv2",
        "IPython",
        "jupyter",
    ]

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir" if onedir else "--onefile",
        "--windowed",
        "--name",
        "SelfAwareWaiter",
        "--icon",
        str(ico_path),
        "--add-data",
        f"{assets_src}{sep}assets",
        "--add-data",
        f"{weights_src}{sep}ml/checkpoints",
        "--collect-all",
        "pygame",
    ]
    for mod in excludes:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(PROJECT_ROOT / "main.py"))

    print("[Build] Running PyInstaller:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)

    if onedir:
        out_path = PROJECT_ROOT / "dist" / "SelfAwareWaiter" / "SelfAwareWaiter.exe"
    else:
        out_path = PROJECT_ROOT / "dist" / "SelfAwareWaiter.exe"

    if out_path.exists():
        mb = out_path.stat().st_size / (1024.0 * 1024.0)
        print(f"[Build] Success -> {out_path} ({mb:.2f} MB)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone SelfAwareWaiter executable.")
    parser.add_argument("--onedir", action="store_true", help="Build --onedir folder instead of --onefile.")
    args = parser.parse_args()
    build(onedir=args.onedir)


if __name__ == "__main__":
    main()
