import os
import streamlit as st
from search_engine import PodcastSearch, MusicSearch, get_llm, understand_query, generate_answer

st.set_page_config(page_title="TalkTrack", page_icon="🎧")
os.environ["HF_TOKEN"] = st.secrets["HF_TOKEN"]
os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]


@st.cache_resource(show_spinner="Podkast datası yüklənir...")
def load_podcast():
    return PodcastSearch()


@st.cache_resource(show_spinner="Mahnı datası yüklənir (ilk dəfə 1-3 dəqiqə)...")
def load_music():
    return MusicSearch()


@st.cache_resource
def load_llm():
    return get_llm()


st.title("🎧 TalkTrack")
use_ai = st.toggle("🤖 AI köməkçi (Gemini)", value=True)
tab_music, tab_podcast = st.tabs(["🎵 Mahnı", "🎙️ Podkast"])

# ---------- Mahnı ----------
with tab_music:
    st.write(
        "Mahnı haqqında xatırladıqlarınızı yazın: mövzu, hadisələr, janr, dövr və ya sözlər. "
        'Dəqiq xatırladığınız sözləri dırnaqda yazın: "is this the real life"'
    )
    music_query = st.text_area(
        "Sorğu",
        placeholder="2000-ci illərin rap mahnısı, ata qızlarına danışır, onları heç vaxt tərk etməyəcəyini deyir",
    )
    if st.button("Axtar", key="music_btn") and music_query:
        engine = load_music()
        search_text, filters = music_query, None

        # 1) LLM sorğunu anlayır
        if use_ai:
            try:
                with st.spinner("AI sorğunu təhlil edir..."):
                    filters = understand_query(load_llm(), music_query)
                search_text = filters["search_text"]
            except Exception as e:
                st.warning(f"AI sorğunu anlaya bilmədi, adi axtarış edilir ({e})")

        # 2) Hibrid axtarış
        with st.spinner("Axtarılır..."):
            results, filters = engine.search(search_text, filters=filters)

        found = []
        if filters["tag"]:
            found.append(f"janr: {filters['tag']}")
        if filters["year_from"]:
            found.append(f"il: {filters['year_from']}–{filters['year_to']}")
        if filters["phrases"]:
            found.append("sözlər: " + ", ".join(filters["phrases"]))
        if found:
            st.caption("Sorğudan tapılanlar → " + " · ".join(found))

        # 3) LLM cavab yazır
        if use_ai and not results.empty:
            try:
                with st.spinner("AI cavab yazır..."):
                    answer = generate_answer(load_llm(), music_query, results, kind="music")
                st.success(answer)
            except Exception as e:
                st.warning(f"AI cavab yaza bilmədi ({e})")

        for i, r in enumerate(results.itertuples(), 1):
            st.subheader(f"{i}. {r.title} — {r.artist}")
            st.caption(f"{r.tag} · {r.year} · {r.views:,} baxış · niyə tapıldı: {r.why}")
            with st.expander("Uyğun gələn hissə"):
                st.text(r.snippet)

# ---------- Podkast ----------
with tab_podcast:
    query = st.text_input("Podkastlarda nə axtarırsınız?")
    if st.button("Axtar", key="podcast_btn") and query:
        results = load_podcast().search(query)

        if use_ai:
            try:
                with st.spinner("AI cavab yazır..."):
                    answer = generate_answer(load_llm(), query, results, kind="podcast")
                st.success(answer)
            except Exception as e:
                st.warning(f"AI cavab yaza bilmədi ({e})")

        for i, r in enumerate(results.itertuples(), 1):
            st.subheader(f"{i}. {r.podcast_title}")
            st.caption(f"{r.episode_title} · oxşarlıq: {r.score:.2f}")
            st.write(r.text)