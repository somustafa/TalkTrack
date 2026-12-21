import os
import re
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import faiss
from huggingface_hub import hf_hub_download
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

DATA_REPO = "SONAAMUS/talktrack-data"


def download(filename):
    # Faylı Hugging Face-dən endirir (ikinci dəfə yaddaşdan götürür)
    return hf_hub_download(
        repo_id=DATA_REPO,
        filename=filename,
        repo_type="dataset",
        token=os.environ.get("HF_TOKEN"),
    )


def make_index(embeddings):
    embeddings = np.asarray(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


# ==================== PODKAST ====================
class PodcastSearch:
    def __init__(self):
        self.chunks = pd.read_parquet(download("podcast_chunks.parquet"))
        self.index = make_index(np.load(download("podcast_embeddings.npy")))
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def search(self, query, top_k=5):
        query_embedding = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(query_embedding, top_k)

        results = self.chunks.iloc[indices[0]].copy()
        results["score"] = scores[0]
        return results


# ==================== MAHNI ====================
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

GENRE_WORDS = {
    "rap": ["rap", "hip hop", "hip-hop", "trap"],
    "pop": ["pop"],
    "rock": ["rock", "metal", "punk", "grunge"],
    "rb": ["r&b", "rnb", "soul"],
    "country": ["country"],
}


def tokenize(text):
    text = str(text).lower().replace("'", "").replace("’", "")
    return re.findall(r"[a-z0-9]+", text)


def parse_filters(query):
    """Sorğudan janr, il və dırnaq içindəki sözləri çıxarır (Colab-dakı #10)."""
    q = query.lower()
    f = {"tag": None, "year_from": None, "year_to": None, "phrases": []}

    f["phrases"] = [p.strip() for p in re.findall(r'["“]([^"”]+)["”]', query) if p.strip()]

    for tag, words in GENRE_WORDS.items():
        if any(re.search(rf"(?<![\w&-]){re.escape(w)}(?![\w&-])", q) for w in words):
            f["tag"] = tag
            break

    m = re.search(r"\b((?:19|20)\d{2})\s*(?:-|to|and)\s*((?:19|20)\d{2})\b", q)
    if m:
        f["year_from"], f["year_to"] = int(m.group(1)), int(m.group(2))
        return f
    m = re.search(r"\b(?:(early|mid|late)[\s-]+)?'?((?:19|20)?\d0)s\b", q)
    if m:
        decade = int(m.group(2))
        if decade < 100:
            decade = 1900 + decade if decade >= 30 else 2000 + decade
        lo, hi = {"early": (0, 3), "mid": (3, 6), "late": (6, 9)}.get(m.group(1), (0, 9))
        f["year_from"], f["year_to"] = decade + lo, decade + hi
        return f
    m = re.search(r"\b((?:19|20)\d{2})\b", q)
    if m:
        f["year_from"] = f["year_to"] = int(m.group(1))
    return f


class MusicSearch:
    def __init__(self):
        # Colab-da hazırladığımız fayllar
        self.songs = pd.read_parquet(download("music_songs.parquet"))
        self.chunks = pd.read_parquet(download("music_chunks.parquet"))
        self.index = make_index(np.load(download("music_embeddings.npy")))
        self.chunk_song = self.chunks["song_idx"].values

        self.model = SentenceTransformer("BAAI/bge-base-en-v1.5")
        self.reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=256)

        # BM25 və dəqiq ifadə axtarışı üçün (Colab-dakı #9)
        self.bm25 = BM25Okapi([
            tokenize(f"{t} {a} {l}")
            for t, a, l in zip(self.songs["title"], self.songs["artist"], self.songs["lyrics"])
        ])
        self.lyrics_norm = self.songs["lyrics"].map(lambda x: " " + " ".join(tokenize(x)) + " ")
        self.title_norm = self.songs["title"].map(lambda x: " ".join(tokenize(x))).values
        self.views = self.songs["views"].fillna(0).values.astype(float)
        self.years = self.songs["year"].values.astype(float)
        self.tags = self.songs["tag"].values

    def search(self, query, top_k=5, pool=200, filters=None):
        """Colab-dakı #12: 4 axtarış → RRF → janr/il bonusu → reranker (ilk 10)."""
        f = filters or parse_filters(query)
        scores = defaultdict(float)
        why = defaultdict(list)
        best_chunk = {}

        def add_ranking(name, ranked_songs, weight):
            for rank, s in enumerate(ranked_songs):
                scores[s] += weight / (60 + rank + 1)
                if rank < 5:
                    why[s].append(f"{name}#{rank + 1}")

        # A) Semantik axtarış
        q_emb = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True).astype("float32")
        _, chunk_ids = self.index.search(q_emb, pool * 5)
        semantic = []
        for ci in chunk_ids[0]:
            if ci < 0:
                continue
            s = int(self.chunk_song[ci])
            if s not in best_chunk:
                best_chunk[s] = int(ci)
                semantic.append(s)
            if len(semantic) >= pool:
                break
        add_ranking("semantic", semantic, 1.0)

        # B) BM25
        tokens = tokenize(query)
        if tokens:
            bm = self.bm25.get_scores(tokens)
            top = np.argsort(-bm)[:pool]
            add_ranking("bm25", [int(i) for i in top if bm[i] > 0], 1.0)

        # C) Dəqiq ifadə + D) Mahnının adı
        phrases = f["phrases"] or ([query] if len(tokens) <= 8 else [])
        for p in phrases:
            p_norm = " " + " ".join(tokenize(p)) + " "
            if len(p_norm.split()) < 2:
                continue
            hits = np.flatnonzero(self.lyrics_norm.str.contains(p_norm, regex=False).values)
            hits = hits[np.argsort(-self.views[hits])][:pool]
            add_ranking("phrase", hits.tolist(), 2.0)

            title_hits = np.flatnonzero(self.title_norm == p_norm.strip())
            title_hits = title_hits[np.argsort(-self.views[title_hits])]
            add_ranking("title", title_hits.tolist(), 2.0)

        # E) Janr / il bonusu + populyarlıq
        cand = np.array(list(scores.keys()))
        final = np.array([scores[s] for s in cand])
        if f["tag"]:
            final += 0.01 * (self.tags[cand] == f["tag"])
        if f["year_from"] is not None:
            yrs = self.years[cand]
            final += 0.01 * ((yrs >= f["year_from"]) & (yrs <= f["year_to"]))
        final += 0.002 * np.log10(self.views[cand] + 1) / 7
        order = cand[np.argsort(-final)].tolist()

        # F) Reranker: ilk 10 nəticəni yenidən sıralayır
        head = order[:10]
        pairs = []
        for s in head:
            text = self.chunks["text"].iat[best_chunk[s]] if s in best_chunk else self.songs["lyrics"].iat[s][:600]
            pairs.append((query, f"{self.songs['title'].iat[s]} by {self.songs['artist'].iat[s]}. {text}"))
        rr = self.reranker.predict(pairs)
        rr_order = [head[i] for i in np.argsort(-np.asarray(rr))]
        combined = defaultdict(float)
        for rank, s in enumerate(head):
            combined[s] += 1 / (60 + rank + 1)
        for rank, s in enumerate(rr_order):
            combined[s] += 1 / (60 + rank + 1)
            if rank < 5:
                why[s].append(f"rerank#{rank + 1}")
        order = sorted(head, key=lambda s: -combined[s]) + order[10:]

        # Nəticə cədvəli
        rows = []
        for s in order[:top_k]:
            year = self.years[s]
            rows.append({
                "title": self.songs["title"].iat[s],
                "artist": self.songs["artist"].iat[s],
                "tag": self.tags[s],
                "year": "?" if np.isnan(year) else str(int(year)),
                "views": int(self.views[s]),
                "why": ", ".join(why[s]),
                "snippet": self.chunks["text"].iat[best_chunk[s]] if s in best_chunk else self.songs["lyrics"].iat[s][:400],
            })
        return pd.DataFrame(rows), f


# ==================== LLM (Gemini) ====================
GEMINI_MODEL = "gemini-3.5-flash-lite"   # ən sürətli model; xəta versə "gemini-3.1-flash-lite" yazın


def get_llm():
    from google import genai
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def ask_llm(client, prompt, json_mode=False):
    config = {"response_mime_type": "application/json"} if json_mode else None
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt, config=config)
    return response.text


def understand_query(client, user_query):
    """1-ci LLM addımı: istifadəçinin sərbəst mətnini axtarış üçün hissələrə ayırır."""
    prompt = f"""You help search a database of English song lyrics.
The user describes a song they remember. They may write in any language.

Return JSON with these keys:
- "search_text": English description of the song's story, theme and mood, plus any lyrics the user remembers.
  If you are confident which song it is, also add its title and artist.
- "tag": one of "rap", "pop", "rock", "rb", "country", or null
- "year_from", "year_to": integers or null
- "phrases": exact English lyric fragments the user remembers, or []

User text: {user_query}"""
    data = json.loads(ask_llm(client, prompt, json_mode=True))
    return {
        "search_text": data.get("search_text") or user_query,
        "tag": data.get("tag"),
        "year_from": data.get("year_from"),
        "year_to": data.get("year_to") or data.get("year_from"),
        "phrases": data.get("phrases") or [],
    }


def generate_answer(client, user_query, results, kind="music"):
    """2-ci LLM addımı: tapılan nəticələrə əsasən cavab yazır."""
    lines = []
    for i, r in enumerate(results.itertuples(), 1):
        if kind == "music":
            lines.append(f"[{i}] {r.title} — {r.artist} ({r.year}, {r.tag})\nParça: {r.snippet[:300]}")
        else:
            lines.append(f"[{i}] {r.podcast_title} — {r.episode_title}\nParça: {r.text[:400]}")
    context = "\n\n".join(lines)

    what = "mahnını" if kind == "music" else "podkast hissəsini"
    prompt = f"""Sən axtarış köməkçisisən. Yalnız aşağıdakı siyahıdan istifadə et, siyahıda olmayan heç nə uydurma.

İstifadəçinin sorğusu: {user_query}

Axtarış nəticələri:
{context}

Ən uyğun {what} seç, [nömrə] ilə göstər və 2-3 cümlə ilə niyə uyğun olduğunu izah et.
Heç biri uyğun deyilsə, bunu açıq de. İstifadəçinin yazdığı dildə cavab ver."""
    return ask_llm(client, prompt)