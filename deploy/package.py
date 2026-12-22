"""Build the AWS Lambda zip with CPython 3.12 x86-64 Linux wheels on any OS."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist"
TARGET = OUT / "function.zip"


def package():
    if json.loads((ROOT / "models/manifest.json").read_text())["model"] != "XGBoost":
        raise ValueError("This Lambda build requires the native XGBoost winner.")
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as stage:
        base = Path(stage)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-compile",
                "--platform",
                "manylinux_2_28_x86_64",
                "--platform",
                "manylinux_2_27_x86_64",
                "--platform",
                "manylinux_2_17_x86_64",
                "--platform",
                "manylinux2014_x86_64",
                "--implementation",
                "cp",
                "--abi",
                "cp312",
                "--python-version",
                "3.12",
                "--only-binary=:all:",
                "-r",
                str(ROOT / "requirements-api.txt"),
                "-c",
                str(ROOT / "requirements-lock.txt"),
                "--target",
                stage,
            ],
            check=True,
        )
        for rel in ("web", "examples"):
            shutil.copytree(ROOT / rel, base / rel)
        for pattern in (
            "fraud/__init__.py",
            "fraud/api.py",
            "fraud/dashboard.py",
            "fraud/schema.py",
            "fraud/scoring.py",
            "fraud/lambda_handler.py",
            "models/manifest.json",
            "models/classifier.json",
            "reports/selection.json",
            "reports/holdout.json",
            "reports/validation_policy.json",
        ):
            dest = base / pattern
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / pattern, dest)
        with ZipFile(TARGET, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
            for path in sorted(base.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(base)
                if set(rel.parts) & {"tests", "__pycache__", "bin"}:
                    continue
                bundle.write(path, rel.as_posix())
            size = sum(i.file_size for i in bundle.infolist())
        print(
            f"{TARGET.name}: {size / 2**20:.1f} MiB expanded, {TARGET.stat().st_size / 2**20:.1f} MiB compressed"
        )
        if size >= 250 * 2**20:
            raise ValueError("Exceeds Lambda's expanded deployment limit")


if __name__ == "__main__":
    package()
