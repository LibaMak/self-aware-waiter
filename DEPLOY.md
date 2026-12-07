# Developer Deployment Guide (`Self-Aware Waiter`)

Instructions for rebuilding, updating ML weights, and distributing the standalone executable.

---

## Requirements & Target Architecture

- **Windows build**: Must be built on **64-bit Windows 10/11** (`x86_64`) to produce a 64-bit Windows `.exe`. PyInstaller binaries target the **same OS and CPU architecture** as the build machine.
- Build dependencies:
  ```bash
  pip install -r requirements.txt
  pip install pyinstaller pillow
  ```
  *(Developer training/export also requires `ml/requirements-ml.txt`.)*

---

## Rebuilding the Windows `.exe`

1. Run the Python build script (or double-click `build_exe.bat`):
   ```bash
   python build_exe.py
   ```
   - Outputs single-file `dist/SelfAwareWaiter.exe` (`--onefile --windowed`, excludes `torch`, `matplotlib`, `cv2`, `pytest`, `tkinter`).
   - Generates `assets/icon.ico` & `assets/icon.png` automatically if missing.
   - To build a folder bundle instead (faster startup, useful for debugging):
     ```bash
     python build_exe.py --onedir
     ```

2. Verify the built `.exe` in a clean environment:
   ```bash
   dist\SelfAwareWaiter.exe --selftest
   ```
   Confirm it prints `OK` and exits with code `0`.

---

## Refreshing Weights After Retraining

Whenever you retrain the DQN or 3-MLP Self-Model ensemble:

```bash
# 1. Retrain PyTorch models (saves ml/checkpoints/dqn.pt & selfmodel_0..2.pt)
python -m ml.run_all

# 2. Export pure-NumPy inference bundle (ml/checkpoints/weights.npz)
python tools/export_weights.py

# 3. Verify NumPy agent matches PyTorch agent (< 1e-4)
python -m pytest tests/test_np_agent.py -v

# 4. Rebuild the standalone executable
python build_exe.py
```

---

## Building on macOS / Linux

PyInstaller cannot cross-compile from Windows to macOS/Linux (or vice versa). To package for macOS or Linux:

1. Clone/copy the repository onto a macOS or Linux machine with Python 3.10+.
2. Install runtime + build dependencies (`pip install -r requirements.txt pyinstaller pillow`).
3. Ensure `ml/checkpoints/weights.npz` is present (no PyTorch needed if `weights.npz` is already committed).
4. Run:
   ```bash
   python build_exe.py
   ```
   (`build_exe.py` uses `os.pathsep` automatically for `--add-data`, and `utils/paths.py` stores saves under `~/.selfawarewaiter/` on macOS/Linux.)

---

## Packaging & Uploading a Release

Create the shareable zip (`release/SelfAwareWaiter_Windows.zip` containing `SelfAwareWaiter.exe` + `README.txt`):

```powershell
Compress-Archive -Path dist\SelfAwareWaiter.exe, release\README.txt -DestinationPath release\SelfAwareWaiter_Windows.zip -Force
```

- **GitHub Releases**:
  1. Go to the GitHub repository -> **Releases** -> **Draft a new release**.
  2. Create a tag (e.g. `v1.0.0`), attach `release/SelfAwareWaiter_Windows.zip`, and note the 64-bit Windows 10/11 requirement + SmartScreen ("More info" -> "Run anyway").
- **Google Drive**:
  Upload `release/SelfAwareWaiter_Windows.zip` (keep it zipped so Chrome/Drive doesn't block a raw `.exe` download) and share the link with your teammates/evaluators.
