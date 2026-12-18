"""Small offline fixtures. Input order and colors are known without a model."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path

from PIL import Image

RED = (242, 14, 14)
BLUE = (11, 16, 240)


def image(color=RED):
    buf = BytesIO()
    Image.new("RGB", (160, 128), color).save(buf, "PNG")
    return buf.getvalue()


def data_url(blob):
    return "data:image/png;base64," + base64.b64encode(blob).decode("ascii")


def movie(colors=(RED, BLUE), fps=8, seconds=4, codec="mpeg4"):
    import av
    buf = BytesIO()
    with av.open(buf, "w", format="mp4") as mp4:
        stream = mp4.add_stream(codec, rate=fps)
        stream.width, stream.height = 160, 128
        stream.pix_fmt = "yuv420p"
        stream.thread_count = 1
        for n in range(seconds * fps):
            color = colors[n * len(colors) // (seconds * fps)]
            frame = av.VideoFrame.from_image(Image.new("RGB", (160, 128), color))
            frame.pts = n
            for packet in stream.encode(frame):
                mp4.mux(packet)
        for packet in stream.encode():
            mp4.mux(packet)
    return buf.getvalue()


def pdf(text="Casebook key WILLOW-1754"):
    body = b"BT /F1 16 Tf 30 170 Td (" + text.encode("ascii") + b") Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 240] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(body) + body + b"\nendstream"
    ]
    result = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(result))
        result += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(result)
    result += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % n for n in offsets)
    return result + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref


def scan():
    b = BytesIO()
    Image.new("RGB", (160, 128), BLUE).save(b, "PDF")
    return b.getvalue()


def fake_video_export(path):
    path = Path(path)
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(json.dumps(dict(image_token_id=7, video_token_id=8,
        vision_config=dict(patch_size=16, spatial_merge_size=2, temporal_patch_size=2))))
    (path / "preprocessor_config.json").write_text(json.dumps(dict(patch_size=16, merge_size=2,
        temporal_patch_size=2, size=dict(shortest_edge=4096, longest_edge=1048576))))
    (path / "video_preprocessor_config.json").write_text(json.dumps(dict(
        min_frames=4, max_frames=400, patch_size=16, temporal_patch_size=2, merge_size=2,
        fps=2.0, max_video_tokens=768, size=dict(shortest_edge=4096))))
    for suffix in (".bin", ".xml"):
        (path / ("openvino_vision_embeddings_model" + suffix)).write_bytes(b"test fixture only")
    return dict(task="text-generation", pipeline="vlm", path=str(path), context_limit=4096)


def attach(model, name, blob):
    from lazyrig.attachments import prepare_attachment
    return prepare_attachment(dict(name=name, model=model.get("id", "fixture"),
                                  data=base64.b64encode(blob).decode("ascii")), model)
