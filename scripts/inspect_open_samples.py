import json
import zipfile
from collections import Counter

from http_range_zip import HTTPRangeReader

URLS = {
    "icsens": "https://data.uni-hannover.de/vault/icsens/nguyen/multi-view-pedestrian-tracking/view1.zip",
    "personpath": "https://tracking-dataset-eccv-2022.s3.amazonaws.com/dataset/raw_data/videos.zip",
}
for name, url in URLS.items():
    with HTTPRangeReader(url) as source, zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        print(name, "entries", len(names), "first", json.dumps(names[:12]))
        print("top folders", Counter(path.split('/')[1] if '/' in path else '.' for path in names).most_common(15))
        print("last", json.dumps(names[-15:]))
        if name == "personpath":
            print("small videos", [(entry.filename, entry.file_size) for entry in sorted(archive.infolist(), key=lambda value:value.file_size)[:15]])
        for path in names:
            if path.lower().endswith(".txt") and "read" in path.lower() and archive.getinfo(path).file_size < 20000:
                print(path, archive.read(path).decode("utf-8", errors="replace")[:12000])
                break
        print("Read only", source.downloaded, "of", source.size, "bytes", flush=True)
