"""AskMyDocs web app.   Run:  streamlit run app.py"""
import streamlit as st

import rag

st.set_page_config(page_title="AskMyDocs", page_icon="📄", layout="wide")
st.title("📄 AskMyDocs")
st.caption("Ask questions about your own documents. Answers come only from your files, with sources. "
           "Powered by the Endee vector database + Gemini.")

# ---------------- sidebar: documents ----------------
with st.sidebar:
    try:
        rag.index_names()
        st.success("Endee connected")
    except Exception as e:  # noqa: BLE001
        st.error(f"Endee not reachable at {rag.ENDEE_URL}. Run `docker compose up -d`.\n\n{e}")
        st.stop()
    if not rag.GEMINI_API_KEY:
        st.error("GEMINI_API_KEY missing in .env")
        st.stop()

    st.header("Your documents")
    files = st.file_uploader("Add PDF, TXT or MD files", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Add to Endee", type="primary", disabled=not files):
        for f in files:
            with st.spinner(f"Reading and embedding {f.name}..."):
                try:
                    r = rag.add_document(f.name, f.getvalue())
                    st.toast(f"Added {f.name} ({r['chunks']} chunks)")
                except Exception as e:  # noqa: BLE001
                    st.error(f"{f.name}: {e}")

    reg = rag.load_registry()
    if not reg:
        st.info("No documents yet. Upload some, or run `python cli.py add sample_docs`.")
    for doc, info in reg.items():
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"**{info['file']}**  \n{info['chunks']} chunks · {info['added']}")
        if c2.button("🗑", key=f"del-{doc}", help="Remove from Endee"):
            rag.remove_document(doc)
            st.rerun()

    st.header("Search settings")
    only = st.multiselect("Search only in", list(reg), format_func=lambda d: reg[d]["file"],
                          help="Uses an Endee filter on the 'doc' field")
    top_k = st.slider("Passages to retrieve", 2, 8, 4)

# ---------------- chat ----------------
if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        for i, s in enumerate(turn.get("sources", []), 1):
            with st.expander(f"[{i}] {s['file']} · page {s['page']} · similarity {s['score']}"):
                st.markdown(s["text"].replace("#", "\\#"))

question = st.chat_input("Ask something, e.g. 'How many sick leaves do I get?'")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    try:
        with st.spinner("Searching Endee and writing the answer..."):
            res = rag.ask(question, top_k, only or None)
        st.session_state.history.append({"role": "assistant", "content": res["answer"], "sources": res["sources"]})
    except Exception as e:  # noqa: BLE001
        st.session_state.history.append({"role": "assistant", "content": f"⚠️ {e}"})
    st.rerun()
