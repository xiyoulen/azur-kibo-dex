# Build with tools/build_portable.py from a Windows Python 3.11 x64 environment.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH).parent
icon = root / "assets" / "app_icon.ico"

data_files = [
    (str(root / relative_path), target)
    for relative_path, target in (
        ("data/kibo_db.json", "data"),
        ("data/kibo_habitats.json", "data"),
        ("assets/app_icon.ico", "assets"),
        ("assets/habitat_maps", "assets/habitat_maps"),
        ("assets/ui_templates", "assets/ui_templates"),
        ("assets/wiki_thumbs", "assets/wiki_thumbs"),
        ("app/templates", "app/templates"),
    )
    if (root / relative_path).exists()
]
if (root / "app" / "static").is_dir():
    data_files.append((str(root / "app" / "static"), "app/static"))
data_files.extend((str(path), "assets/pixel_sprites") for path in (root / "assets" / "pixel_sprites").glob("*.png"))
data_files.extend(collect_data_files("rapidocr_onnxruntime"))

onnx_binaries = []
try:
    onnx_binaries.extend(collect_dynamic_libs("onnxruntime"))
except Exception:
    pass

analysis = Analysis(
    [str(root / "main.pyw")],
    pathex=[str(root)],
    datas=data_files,
    binaries=onnx_binaries,
    hiddenimports=[
        "win32timezone",
        "pywintypes",
        "win32api",
        "win32con",
        "win32gui",
        "win32ui",
        "winsound",
    ],
    excludes=[
        "torch",
        "torchvision",
        "torchaudio",
        "tensorflow",
        "keras",
        "jax",
        "scipy",
        "matplotlib",
        "pandas",
        "sklearn",
        "sympy",
        "numba",
        "llvmlite",
        "transformers",
        "diffusers",
        "accelerate",
        "datasets",
        "tokenizers",
        "huggingface_hub",
        "gradio",
        "fastapi",
        "uvicorn",
        "starlette",
        "websockets",
        "aiohttp",
        "httpx",
        "anyio",
        "soundfile",
        "librosa",
        "edge_tts",
        "av",
        "moviepy",
        "IPython",
        "jupyter",
        "notebook",
        "pytest",
        "unittest",
        "tkinter",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "wx",
        "webview",
        "clr",
        "pythonnet",
        "clr_loader",
        "cryptography",
        "Pythonwin",
        "pywin",
        # 剔除未使用的重型 Qt6 子模块，显著缩减 `_internal` 体积并加速在线热更新下载
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtWebChannel",
        "PySide6.QtWebSockets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.QtQuick3D",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.Qt3DInput",
        "PySide6.Qt3DLogic",
        "PySide6.Qt3DAnimation",
        "PySide6.Qt3DExtras",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtSpatialAudio",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtGraphs",
        "PySide6.QtDesigner",
        "PySide6.QtHelp",
        "PySide6.QtSql",
        "PySide6.QtNetworkAuth",
        "PySide6.QtBluetooth",
        "PySide6.QtNfc",
        "PySide6.QtPositioning",
        "PySide6.QtLocation",
        "PySide6.QtSensors",
        "PySide6.QtSerialPort",
        "PySide6.QtSerialBus",
        "PySide6.QtRemoteObjects",
        "PySide6.QtScxml",
        "PySide6.QtStateMachine",
        "PySide6.QtSvgWidgets",
        "PySide6.QtTest",
        "PySide6.QtTextToSpeech",
        "PySide6.QtUiTools",
        "PySide6.QtXml",
    ],
)
pyz = PYZ(analysis.pure)
executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="星临图志助手",
    icon=str(icon),
    console=False,
    uac_admin=True,
    upx=False,
)
bundle = COLLECT(executable, analysis.binaries, analysis.datas, name="星临图志助手", upx=False)
