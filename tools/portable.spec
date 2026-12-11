# Build with tools/build_portable.py from a Windows Python 3.11 x64 environment.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH).parent
icon = root / "assets" / "app_icon.ico"
data_files = [
    (str(root / relative_path), target)
    for relative_path, target in (
        ("data/default_config.json", "data"),
        ("data/kibo_db.json", "data"),
        ("data/kibo_habitats.json", "data"),
        ("assets/app_icon.ico", "assets"),
        ("assets/habitat_maps", "assets/habitat_maps"),
        ("assets/ui_templates", "assets/ui_templates"),
        ("templates", "templates"),
    )
]
data_files.extend((str(path), "assets/pixel_sprites") for path in (root / "assets" / "pixel_sprites").glob("*.png"))
data_files.extend(collect_data_files("rapidocr_onnxruntime"))

analysis = Analysis(
    [str(root / "web_ui.pyw")],
    pathex=[str(root)],
    datas=data_files,
    binaries=collect_dynamic_libs("webview"),
    hiddenimports=["win32timezone", "mss.windows", "webview.platforms.winforms", "webview.platforms.edgechromium"],
    excludes=[
        "torch", "torchvision", "torchaudio", "tensorflow", "keras", "jax",
        "scipy", "matplotlib", "pandas", "sklearn", "sympy", "numba", "llvmlite",
        "transformers", "diffusers", "accelerate", "datasets", "tokenizers", "huggingface_hub",
        "gradio", "fastapi", "uvicorn", "starlette", "websockets", "aiohttp", "httpx", "anyio",
        "soundfile", "librosa", "edge_tts", "av", "moviepy",
        "IPython", "jupyter", "notebook", "pytest", "unittest",
        "tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "wx",
    ],
)
pyz = PYZ(analysis.pure)
executable = EXE(
    pyz, analysis.scripts, [],
    exclude_binaries=True,
    name="星临图志助手",
    icon=str(icon),
    console=False,
    uac_admin=True,
    upx=False,
)
bundle = COLLECT(executable, analysis.binaries, analysis.datas, name="星临图志助手", upx=False)
