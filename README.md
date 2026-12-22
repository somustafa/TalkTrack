# 🎧 TalkTrack

**Find a song or a podcast moment from whatever you remember about it.**

TalkTrack is a Retrieval-Augmented Generation (RAG) search app with two modes:

- 🎵 **Song search.** Describe a song in your own words: its story, mood, genre, era, or a few lyrics you remember. TalkTrack finds it in about 15,000 popular songs and explains why it matches.
- 🎙️ **Podcast search.** Search podcast transcripts by topic and jump to the part where it is discussed.

Queries can be written in any language. Gemini translates and structures them before the search runs.

```
"70s rock song, a man tells his mother he killed someone"
        ↓
1. Bohemian Rhapsody — Queen (rock · 1975)
   🤖 "This is most likely Bohemian Rhapsody: the narrator confesses to his mother..."
```

---

## ✨ Features

| | |
|---|---|
| **Hybrid retrieval** | Semantic search (embeddings), BM25 keyword search, exact phrase match and title match, combined with Reciprocal Rank Fusion (RRF) |
| **Reranking** | A cross-encoder re-scores the top candidates against the query |
| **Metadata boosts** | Genre and year (decade, ranges like "late 90s") lift matching songs |
| **LLM query understanding** | Gemini turns a free-form description, in any language, into search text, filters and remembered lyrics |
| **Grounded answers** | Gemini picks the best result **only from the retrieved list** and explains why |
| **Explainable results** | Every result shows which retrievers found it (`semantic#1, bm25#2, rerank#1`) |

---

## 🏗️ Architecture

```
            ┌──────────────── Offline (Google Colab, GPU) ────────────────┐
            │  Genius lyrics (Kaggle) ─┐                                  │
            │  SPoRC podcasts (HF) ────┼─► clean → chunk → embed ─► export│
            └──────────────────────────┼──────────────────────────┬───────┘
                                       │                          ▼
                                       │          Hugging Face dataset (private)
                                       │                          │
            ┌──────────────── Online (Streamlit app) ─────────────▼───────┐
            │  User query                                                 │
            │     │                                                       │
            │     ▼  Gemini: understand query (filters, English text)     │
            │  ┌──────────┬──────────┬──────────┬──────────┐              │
            │  │ Semantic │   BM25   │  Phrase  │  Title   │              │
            │  │ (FAISS)  │          │          │          │              │
            │  └────┬─────┴────┬─────┴────┬─────┴────┬─────┘              │
            │       └──────────┴── RRF ───┴──────────┘                    │
            │                     │  + genre / year boost                 │
            │                     ▼                                       │
            │               Cross-encoder rerank                          │
            │                     │                                       │
            │                     ▼  Gemini: grounded answer              │
            │                  Results                                    │
            └─────────────────────────────────────────────────────────────┘
```

The heavy work (downloading 9 GB of lyrics and computing about 132,000 embeddings) happens **once** in Colab on a GPU. The app only downloads the prepared files and embeds the user's query.

---

## 📁 Project structure

```
TalkTrack/
├── app.py                    # Streamlit UI (tabs, inputs, results, AI answer)
├── search_engine.py          # Retrieval + LLM logic (PodcastSearch, MusicSearch, Gemini)
├── requirements.txt          # Python dependencies
├── notebooks/
│   ├── podcast_rag.ipynb     # Podcast data prep: SPoRC → chunks → embeddings → export
│   └── music_rag_genius.ipynb# Song data prep: Genius → clean → chunks → embeddings → export
├── .streamlit/
│   └── secrets.toml          # API keys (local only, git-ignored)
└── .gitignore
```

---

## 📊 Data

| | Source | What we use |
|---|---|---|
| **Songs** | [Genius Song Lyrics](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information) (Kaggle) | English songs in 5 genres (pop, rap, rock, R&B, country). The 3,000 most-viewed per genre, 15,000 songs → ~132,000 lyric chunks |
| **Podcasts** | [SPoRC](https://huggingface.co/datasets/blitt/SPoRC) (Hugging Face) | Episode transcripts split into 120-word chunks |

Lyrics are copyrighted, so the processed data lives in a **private** Hugging Face dataset and is not included in this repo.

---

## 🧠 Models

| Model | Used for |
|---|---|
| `BAAI/bge-base-en-v1.5` | Song lyric embeddings (semantic search) |
| `BAAI/bge-reranker-base` | Cross-encoder reranking of top song candidates |
| `sentence-transformers/all-MiniLM-L6-v2` | Podcast transcript embeddings |
| Gemini (Flash-Lite) | Query understanding and grounded answer generation |

---

## 🚀 Getting started

### 1. Install

```bash
git clone https://github.com/somustafa/TalkTrack.git
cd TalkTrack
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### 2. Add your keys

Create `.streamlit/secrets.toml`:

```toml
HF_TOKEN = "hf_..."        # Hugging Face token with access to the data repo
GEMINI_API_KEY = "..."     # from Google AI Studio
```

### 3. Run

```bash
streamlit run app.py
```

The first launch downloads the data (~230 MB) and the models, which takes a few minutes. Later launches are fast.

### Rebuilding the data (optional)

Run the notebooks in `notebooks/` on Google Colab with a **T4 GPU**. Store keys in Colab **Secrets** (`HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`). The final cells export the files and upload them to your Hugging Face dataset.

---

## 🔍 Example queries

| Type | Query |
|---|---|
| Title | `shake it off` |
| Remembered lyrics | `"is this the real life"` |
| Description | `rap song from the 2000s, a father talks to his daughters` |
| Any language | `70-ci illərin rok mahnısı, adam anasına kimisə öldürdüyünü deyir` |
| Podcast | `discussion about cinematography and visual storytelling in films` |

Tip: put lyrics you remember exactly in "double quotes" to trigger exact phrase matching.

---

## 🛠️ Tech stack

Python · Streamlit · sentence-transformers · FAISS · rank-bm25 · pandas · Hugging Face Hub · Google Gemini API · Google Colab

---

## 🗺️ Roadmap

- [ ] Deploy to Hugging Face Spaces (Docker) for a public link
- [ ] Quantitative evaluation (Hit@k, MRR) on a labelled query set
- [ ] Hybrid search and query understanding for podcasts
- [ ] Timestamps for podcast results
