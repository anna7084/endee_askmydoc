"""Command line for AskMyDocs.

  python cli.py health                          check Endee + Gemini
  python cli.py add sample_docs                 add every PDF/TXT/MD file in a folder (or one file)
  python cli.py ask "How many sick leaves do I get?"
  python cli.py list                            show indexed documents
  python cli.py evaluate                        retrieval check on the sample documents
"""
import sys
import time
from pathlib import Path

import rag

# (question, document that contains the answer) for the sample_docs folder
EVAL_SET = [
    ("How many days of annual leave do employees get?", "leave-policy"),
    ("Do I need a medical certificate for sick leave?", "leave-policy"),
    ("How long is paternity leave?", "leave-policy"),
    ("Can interns work from home?", "leave-policy"),
    ("What is overfitting and how can I fix it?", "ml-notes"),
    ("Difference between precision and recall", "ml-notes"),
    ("What does a vector database do?", "ml-notes"),
    ("How does RAG reduce hallucinations?", "ml-notes"),
    ("Is liquid damage covered by the warranty?", "laptop-warranty"),
    ("Where do I find my laptop's serial number?", "laptop-warranty"),
    ("How can I extend the warranty to 3 years?", "laptop-warranty"),
    ("How should I charge the battery to keep it healthy?", "laptop-warranty"),
]


def main(args: list[str]) -> None:
    cmd = args[0] if args else "help"
    if cmd == "health":
        print(f"Endee  : {rag.ENDEE_URL} -> indexes {rag.index_names()}")
        print(f"Gemini : {'key found' if rag.GEMINI_API_KEY else 'MISSING - add GEMINI_API_KEY to .env'}")
    elif cmd == "add":
        path = Path(args[1])
        files = [p for p in sorted(path.iterdir()) if p.suffix.lower() in (".pdf", ".txt", ".md")] if path.is_dir() else [path]
        for f in files:
            r = rag.add_document(f.name, f.read_bytes())
            print(f"Added {f.name}: {r['chunks']} chunks")
    elif cmd == "list":
        for doc, info in rag.load_registry().items():
            print(f"{doc:30s} {info['chunks']:4d} chunks   {info['file']}   ({info['added']})")
    elif cmd == "ask":
        res = rag.ask(" ".join(args[1:]))
        print("\n" + res["answer"] + "\n\nSources:")
        for i, s in enumerate(res["sources"], 1):
            print(f"  [{i}] {s['file']} p.{s['page']} (similarity {s['score']}): {s['text'][:100]}...")
    elif cmd == "evaluate":
        hits1 = hits3 = 0
        for q, expected in EVAL_SET:
            found = [rag.slug(s["file"]) for s in rag.search(q, top_k=3)]
            hits1 += found[:1] == [expected]
            hits3 += expected in found
            print(f"  {'OK ' if expected in found else 'MISS'} {q}  ->  {found}")
            time.sleep(0.5)
        n = len(EVAL_SET)
        print(f"\nTop-1 accuracy: {hits1}/{n} = {hits1 / n:.0%}    Top-3 accuracy: {hits3}/{n} = {hits3 / n:.0%}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
