"""Pack the binary model files for hosts that only serve file types they know.

Each file becomes "<name>.wasm": a valid WebAssembly module with one custom section, named
"blob", that holds the original bytes. web/js/engine.js (fetchPacked) reads either form, so the
plain files in web/ keep working locally.

    python tools/package_artifact.py            # writes dist/, a complete copy of web/ in that form
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "models/fairface_resnet34.onnx",
    "models/mobileclip_s0_gender.onnx",
    "models/insightface_genderage.onnx",
    "vendor/mediapipe/face_landmarker.task",
]


def leb128(n: int) -> bytes:
    out = bytearray()
    while True:
        byte, n = n & 0x7F, n >> 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def pack(data: bytes, name: bytes = b"blob") -> bytes:
    body = leb128(len(name)) + name + data
    return b"\0asm" + (1).to_bytes(4, "little") + b"\0" + leb128(len(body)) + body


if __name__ == "__main__":
    web, dist = ROOT / "web", ROOT / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    shutil.copytree(web, dist, ignore=lambda folder, names: [
        n for n in names if (Path(folder) / n).relative_to(web).as_posix() in FILES or n == "clip_prompts.json"])
    for rel in FILES:
        dst = dist / (rel + ".wasm")
        dst.write_bytes(pack((web / rel).read_bytes()))
        print(f"{dst.relative_to(ROOT)}  {dst.stat().st_size:,} bytes")
