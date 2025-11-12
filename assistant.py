import os
import glob
from pathlib import Path
import nltk
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_FOLDER = "documents"

def load_documents():
    path = Path(DOCS_FOLDER)
    if not path.exists():
        print(f"❌ Folder '{DOCS_FOLDER}' not found.")
        return []
    files = sorted(glob.glob(str(path / "*.txt")))
    docs = []
    for f in files:
        with open(f, "r", encoding="utf-8") as fp:
            text = fp.read().strip()
            if text:
                docs.append((os.path.basename(f), text))
    return docs

def build_tfidf(docs):
    texts = [d[1] for d in docs]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix

def get_answer(query, docs, vectorizer, matrix):
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, matrix)[0]
    ranked = sorted(list(enumerate(sims)), key=lambda x: x[1], reverse=True)
    idx, score = ranked[0]
    if score == 0:
        return "🤔 I couldn't find anything related."

    # get the most similar document
    top_doc = docs[idx][1]
    lines = [l.strip() for l in top_doc.split("\n") if l.strip()]
    # Try to find answer lines near the question
    for i, line in enumerate(lines):
        if query.lower().split()[0] in line.lower():  # crude match
            # If the next line starts with "A:", return it
            if i + 1 < len(lines) and lines[i + 1].startswith("A:"):
                return f"📄 From {docs[idx][0]}:\n{lines[i + 1][2:].strip()}"
    # Fallback: use sentence ranking
    sents = sent_tokenize(top_doc)
    sent_vec = vectorizer.transform(sents)
    s_scores = cosine_similarity(q_vec, sent_vec)[0]
    best_sent = sents[s_scores.argmax()]
    return f"📄 From {docs[idx][0]}:\n{best_sent}"

def main():
    print("🤖 Local AI Assistant (Offline) — type 'exit' to quit.")
    docs = load_documents()
    if not docs:
        print("⚠️ No text files found in ./documents/. Add some and rerun.")
        return
    vectorizer, matrix = build_tfidf(docs)
    print(f"✅ Loaded {len(docs)} documents.\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ["exit", "quit"]:
            print("Bot: Goodbye 👋")
            break
        ans = get_answer(q, docs, vectorizer, matrix)
        print("\nBot:", ans, "\n")

if __name__ == "__main__":
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
    main()
