"""Explainable attribute retrieval; no identity inference or model dependencies."""
import math
import re
import unicodedata
from collections import Counter

COLORS = dict(white="white", trang="white", black="black", den="black", toi="black",
              gray="gray", grey="gray", xam="gray", ghi="gray", red="red", do="red",
              orange="orange", cam="orange", brown="brown", nau="brown", yellow="yellow",
              vang="yellow", green="green", luc="green", blue="blue", purple="purple",
              tim="purple", pink="pink", hong="pink", beige="beige", be="beige")
STOP = set("tim kiem nguoi ng mac mau va voi co la cho toi person wearing and".split())


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.lower())
                   if unicodedata.category(c) != "Mn").replace("đ", "d")


def query_terms(query):
    text = re.sub(r"^tim (kiem )?(?=nguoi|ng\b|ao\b|quan\b)", "", normalize(query))
    text = re.sub(r"xanh (duong|bien)", "blue", text)
    text = re.sub(r"xanh (la cay|la|luc)", "green", text)
    terms, part = [], ""
    for word in re.findall(r"[a-z0-9]+", text):
        if word in ("ao", "upper", "shirt"):
            part = "upper"
        elif word in ("quan", "vay", "lower", "pants", "skirt"):
            part = "lower"
        elif word in COLORS:
            terms.append(f"{part}_{COLORS[word]}" if part else COLORS[word])
            part = ""
        elif word not in STOP:
            terms.append(word)
    return list(dict.fromkeys(terms))


def document_terms(track):
    terms = []
    for part in ("upper", "lower"):
        color = (track.get("clothing_colors") or {}).get(part) or {}
        name = color.get("name")
        if name in set(COLORS.values()):
            terms.extend((f"{part}_{name}", name))
    terms.append(normalize(track.get("camera_id", "")))
    if track.get("local_track_id") is not None:
        terms.append(f"l{track['local_track_id']}")
    return [term for term in terms if term]


def build_search_index(tracks):
    """Public, non-biometric search documents, safe to include in viewer JSON."""
    return {"method": "bm25_attributes_v1", "k1": 1.2, "b": .75,
            "score_is_identity_probability": False,
            "documents": [{"track_key": t["track_key"], "terms": document_terms(t)} for t in tracks]}


def rank_people(tracks, query, *, camera_id=None, exclude="", limit=20):
    """AND terms within each OR alternative; unknown evidence never matches.

    Rank on the whole corpus, then apply camera/exclusion filters. Return only
    allowlisted evidence identifiers, never appearance/face embeddings.
    """
    if not isinstance(query, str) or len(query) > 500 or len(exclude) > 500:
        raise ValueError("Query must be text of at most 500 characters")
    if not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    alternatives = [query_terms(q) for q in re.split(r"\s+(?:hoặc|hoac|OR)\s+|\|", query, flags=re.I)]
    alternatives = [terms for terms in alternatives if terms]
    if not alternatives:
        return []
    excluded = query_terms(exclude)
    docs = [document_terms(track) for track in tracks]
    average = sum(map(len, docs)) / len(docs) if docs else 1
    terms = set(term for group in alternatives for term in group)
    df = {term: sum(term in doc for doc in docs) for term in terms}
    hits = []
    for track, doc in zip(tracks, docs):
        if camera_id is not None and track.get("camera_id") != camera_id:
            continue
        if excluded and all(term in doc for term in excluded):
            continue
        counts = Counter(doc)
        scores = []
        for group in alternatives:
            if not all(term in counts for term in group):
                continue
            score = sum(math.log(1 + (len(docs) - df[t] + .5) / (df[t] + .5))
                        * counts[t] * 2.2 / (counts[t] + 1.2 * (.25 + .75 * len(doc) / average))
                        for t in group)
            scores.append((score, group))
        if scores:
            score, matched = max(scores, key=lambda item: item[0])
            hits.append({"track_key": track["track_key"], "camera_id": track["camera_id"],
                         "local_track_id": track["local_track_id"], "score": round(score, 6),
                         "matched_terms": matched, "method": "bm25_attributes_v1",
                         "reason": "Khớp đặc điểm đã quan sát: " + ", ".join(matched)})
    hits.sort(key=lambda hit: (-hit["score"], hit["track_key"]))
    return [{"rank": i + 1, **hit} for i, hit in enumerate(hits[:limit])]
