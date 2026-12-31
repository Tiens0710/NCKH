"""Visual evidence for notebook runs: clothing cards, overlays and portable JSON."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .storage import write_json
from .video_io import H264Writer

SWATCHES = {"black": "#26282d", "white": "#f1f1ec", "gray": "#8e939b",
            "red": "#d94b4b", "orange": "#ef9340", "brown": "#896044",
            "yellow": "#e5cd45", "green": "#50916a", "blue": "#477bb9",
            "purple": "#8a66ae", "pink": "#d583ac", "unknown": "#e2e7ed"}


@lru_cache(maxsize=12)
def font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    # Kaggle may only have fonts bundled inside matplotlib, not OS font packages.
    from matplotlib import get_data_path
    bundled = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    if bundled.is_file():
        return ImageFont.truetype(str(bundled), size)
    return ImageFont.load_default(size=size)


def track_rows(result: dict) -> list[dict]:
    rows = []
    for track in result["tracks"]:
        colors = track["clothing_colors"]
        upper, lower = colors["upper"], colors["lower"]
        rows.append({"Camera": track["camera_id"], "Track": track["local_track_id"],
                     "ID ứng viên": track.get("global_person_id") or "chưa ghép",
                     "Áo (ước lượng)": upper["label"], "Quần/váy (ước lượng)": lower["label"],
                     "Đồng thuận áo": f"{upper['vote_fraction']:.0%}",
                     "Đồng thuận quần/váy": f"{lower['vote_fraction']:.0%}",
                     "Số frame track": track["sample_count"],
                     "Trạng thái": track["association_status"]})
    return rows


def draw_observations(image: np.ndarray, detections: list[dict], face_boxes=()) -> np.ndarray:
    image = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = map(lambda value: int(round(value)), detection["xyxy"])
        local = detection.get("local_track_id")
        # Keep video labels readable; detailed attributes remain in JSON/cards.
        lines = [f"L{local}"] if local is not None else []
        color = (90, 220, 70) if detection.get("association_status") == "candidate" else (20, 190, 250)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        for offset, text in enumerate(lines):
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)[0]
            left = max(0, min(x1, image.shape[1] - size[0] - 8))
            top = max(0, min(y1 + offset * 21, image.shape[0] - 22))
            cv2.rectangle(image, (left, top), (left + size[0] + 8, top + 21), (18, 25, 35), -1)
            cv2.putText(image, text, (left + 4, top + 15), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, (245, 245, 245), 1, cv2.LINE_AA)
    for box in face_boxes:
        x1, y1, x2, y2 = map(round, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (245, 190, 65), 2)
    return image


def render_videos(result: dict, output: Path) -> None:
    """Render bounded-duration observations onto copies; preserve original video pixels."""
    for camera in result["cameras"]:
        source = cv2.VideoCapture(str(output / camera["media_path"]))
        if not source.isOpened():
            source.release()
            raise ValueError(f"Cannot read {camera['media_path']}")
        relative = f"media/{camera['camera_id']}-clothing.mp4"
        writer = None
        position, selected = 0, -1
        try:
            writer = H264Writer(output / relative, camera["fps"], camera["width"], camera["height"])
            frames = camera["frames"]
            max_age = result["config"]["frame_stride"] / camera["fps"] * 1.5
            while True:
                ok, image = source.read()
                if not ok:
                    break
                seconds = position / camera["fps"]
                while selected + 1 < len(frames) and frames[selected + 1]["time_seconds"] <= seconds + 1e-6:
                    selected += 1
                if selected >= 0 and seconds - frames[selected]["time_seconds"] <= max_age:
                    frame = frames[selected]
                    image = draw_observations(image, frame["detections"], frame.get("face_boxes", ()))
                writer.write(image)
                position += 1
        finally:
            source.release()
            if writer is not None:
                writer.close()
        camera["annotated_media_path"] = relative


def render_overview(result: dict, output: Path) -> Path:
    tracks = result["tracks"]
    columns = min(3, max(1, len(tracks)))
    rows = max(1, (len(tracks) + columns - 1) // columns)
    card_width, card_height = 320, 485
    sheet = Image.new("RGB", (columns * card_width, 100 + rows * card_height + 60), "#eaf0f6")
    draw = ImageDraw.Draw(sheet)
    draw.text((18, 14), "KẾT QUẢ TRANG PHỤC THEO CAMERA", font=font(25), fill="#12263f")
    draw.text((18, 52), f"{len(result['cameras'])} camera · {len(tracks)} track · màu ước lượng từ ảnh", font=font(19), fill="#415670")
    for index, track in enumerate(tracks):
        x, y = index % columns * card_width, 100 + index // columns * card_height
        draw.rounded_rectangle((x + 8, y, x + card_width - 8, y + card_height - 12), radius=10, fill="white")
        identity = track.get("global_person_id") or "chưa ghép"
        draw.text((x + 20, y + 10), f"{track['camera_id']}  ·  L{track['local_track_id']}  ·  {identity}?", font=font(22), fill="#183a61")
        with Image.open(output / track["crop_path"]) as source:
            photo = source.convert("RGB")
            photo.thumbnail((270, 255))
            sheet.paste(photo, (x + (card_width - photo.width) // 2, y + 48))
        colors = track["clothing_colors"]
        for offset, part in enumerate(("upper", "lower")):
            entry = colors[part]
            top = y + 315 + offset * 50
            draw.rounded_rectangle((x + 20, top, x + 42, top + 22), radius=4,
                                   fill=SWATCHES[entry["name"]], outline="#98a5b4")
            label = "Áo" if part == "upper" else "Quần/váy"
            draw.text((x + 51, top - 1), f"{label}: {entry['label']}", font=font(19), fill="#183a61")
            draw.text((x + 51, top + 22), f"Đồng thuận: {entry['vote_fraction']:.0%}", font=font(16), fill="#5e6e81")
        draw.text((x + 20, y + 424), f"Tổng hợp {colors['observations']} frame", font=font(17), fill="#5e6e81")
    draw.text((18, sheet.height - 45), "ID có dấu ? là ứng viên ghép; màu trang phục chưa xác nhận danh tính.", font=font(18), fill="#415670")
    path = output / "previews" / "clothing-overview.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=95)
    return path


def display_report(result: dict, output: Path) -> None:
    import pandas as pd
    from IPython.display import Image as NotebookImage, JSON, Markdown, Video, display

    print("Đang tạo ảnh đối chiếu và video có ID tạm...", flush=True)
    overview = render_overview(result, output)
    render_videos(result, output)
    result["clothing_report"] = {"overview_path": overview.relative_to(output).as_posix(),
                                 "agreement_meaning": "Fraction of observed frames supporting the color; not calibrated confidence."}
    write_json(output / "result.json", result)
    display(Markdown("## Kết quả màu áo/quần giữa các camera"))
    display(NotebookImage(filename=str(overview), width=960))
    display(pd.DataFrame(track_rows(result)))
    print("Đồng thuận = tỷ lệ frame cùng nhãn màu. Màu được ước lượng từ vùng thân trên/dưới; ánh sáng, ba lô và che khuất có thể làm sai.")
    if result["links"]:
        display(Markdown("### Các cặp ghép ứng viên hiện tại"))
        display(pd.DataFrame(result["links"]))
    display(Markdown("### Video có khung bao và ID tạm"))
    for camera in result["cameras"]:
        display(Markdown(f"**{camera['camera_id']}**"))
        display(Video(str(output / camera["annotated_media_path"]), embed=True, width=640))
    display(Markdown("### Ví dụ JSON của track đầu tiên"))
    if result["tracks"]:
        track = result["tracks"][0]
        display(JSON({key: track[key] for key in ("camera_id", "local_track_id", "global_person_id", "association_status", "clothing_colors")}, expanded=True))
