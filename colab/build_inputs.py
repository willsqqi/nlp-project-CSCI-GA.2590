"""Build the optional Colab upload ZIP from the checked-out CPU inputs."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "colab/input_sha256.json"


def build():
    output = ROOT / "rebuilt/mnli-hellaswag-colab-review.zip"
    output.parent.mkdir(exist_ok=True)
    manifest = (ROOT / MANIFEST).read_bytes()
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with ZipFile(temp_path, "w") as archive:
            for name, expected in sorted(json.loads(manifest).items()):
                data = (ROOT / name).read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"The checked-out input differs: {name}")
                archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
            archive.writestr(ZipInfo(MANIFEST), manifest, compress_type=ZIP_DEFLATED)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"{output.name} SHA-256 {hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    build()
