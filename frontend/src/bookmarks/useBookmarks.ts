import { useEffect, useRef, useState } from "react";
import { collection, doc, onSnapshot, orderBy, query, runTransaction, serverTimestamp } from "firebase/firestore";
import { fbFirestore } from "../firebase";
import { bookmarkKey, canonicalArxivId } from "./paperId";

export type BookmarkPaper = {
  arxivId: string;
  title: string;
  authors: string;
  date: string;
  category: string;
  abstract: string;
};

type BookmarkList = {
  papers: BookmarkPaper[];
  loading: boolean;
  error?: string;
};

function bookmarkError(error: unknown, fallback: string) {
  if (typeof error === "object" && error !== null && "code" in error) {
    if (error.code === "permission-denied") return "Firebase denied access to your saved research.";
    if (error.code === "unavailable") return "Saved research is temporarily unavailable. Check your connection.";
  }
  return fallback;
}

export function useBookmarks(uid: string) {
  const [list, setList] = useState<BookmarkList>({ papers: [], loading: true });
  const [attempt, setAttempt] = useState(0);
  const pending = useRef(new Set<string>());
  const [writes, setWrites] = useState<Record<string, { saving?: boolean; error?: string }>>({});

  useEffect(() => {
    const db = fbFirestore;
    if (!db) {
      setList({ papers: [], loading: false, error: "Saved research is unavailable." });
      return;
    }

    const timeout = window.setTimeout(() => {
      setList({ papers: [], loading: false, error: "Could not connect to saved research. Try again." });
    }, 10000);
    const unsubscribe = onSnapshot(
      query(collection(db, "users", uid, "bookmarks"), orderBy("savedAt", "desc")),
      { includeMetadataChanges: true },
      (snapshot) => {
        if (snapshot.metadata.fromCache || snapshot.metadata.hasPendingWrites) return;
        window.clearTimeout(timeout);
        setList({ papers: snapshot.docs.map((paper) => paper.data() as BookmarkPaper), loading: false });
      },
      (error) => {
        window.clearTimeout(timeout);
        setList({ papers: [], loading: false, error: bookmarkError(error, "Could not load saved research. Try again.") });
      },
    );
    return () => {
      window.clearTimeout(timeout);
      unsubscribe();
    };
  }, [uid, attempt]);

  const change = async (paper: BookmarkPaper, save: boolean) => {
    const db = fbFirestore;
    const arxivId = canonicalArxivId(paper.arxivId);
    const key = bookmarkKey(arxivId);
    if (!db || !arxivId || !key || list.loading || list.error || pending.current.has(key)) return;

    pending.current.add(key);
    setWrites((current) => ({ ...current, [key]: { saving: save } }));
    try {
      const ref = doc(db, "users", uid, "bookmarks", key);
      await runTransaction(db, async (transaction) => {
        const existing = await transaction.get(ref);
        if (save && !existing.exists()) {
          transaction.set(ref, {
            arxivId,
            title: paper.title.slice(0, 500),
            authors: paper.authors.slice(0, 500),
            date: paper.date.slice(0, 80),
            category: paper.category.slice(0, 200),
            abstract: paper.abstract.slice(0, 20000),
            savedAt: serverTimestamp(),
          });
        } else if (!save && existing.exists()) {
          transaction.delete(ref);
        }
      });
      setWrites((current) => {
        const remaining = { ...current };
        delete remaining[key];
        return remaining;
      });
    } catch (error) {
      setWrites((current) => ({
        ...current,
        [key]: { error: bookmarkError(error, "Could not update this bookmark. Try again.") },
      }));
    } finally {
      pending.current.delete(key);
    }
  };

  return {
    ...list,
    keys: new Set(list.papers.map((paper) => bookmarkKey(paper.arxivId))),
    writes,
    change,
    retry: () => {
      setList({ papers: [], loading: true });
      setAttempt((current) => current + 1);
    },
  };
}

export type Bookmarks = ReturnType<typeof useBookmarks>;
