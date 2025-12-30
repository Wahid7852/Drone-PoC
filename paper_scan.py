import argparse
import glob
import json
import os
import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass(frozen=True)
class Hit:
    term: str
    count: int
    snippets: list[str]


def extract_text(pdf_path: str, page_limit: int | None) -> tuple[int, str]:
    r = PdfReader(pdf_path)
    pages = r.pages if page_limit is None else r.pages[:page_limit]
    text = "\n".join([(p.extract_text() or "") for p in pages])
    return len(r.pages), text


def find_hits(text: str, terms: list[str], snippet_chars: int) -> list[Hit]:
    out: list[Hit] = []
    for term in terms:
        pat = re.compile(re.escape(term), flags=re.IGNORECASE)
        matches = list(pat.finditer(text))
        snippets: list[str] = []
        for m in matches[:6]:
            a = max(0, m.start() - snippet_chars)
            b = min(len(text), m.end() + snippet_chars)
            s = " ".join(text[a:b].split())
            snippets.append(s)
        out.append(Hit(term=term, count=len(matches), snippets=snippets))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--papers-dir", type=str, default=os.path.join("Research Paper"))
    parser.add_argument("--glob", dest="glob_pat", type=str, default="*.pdf")
    parser.add_argument("--page-limit", type=int, default=25)
    parser.add_argument("--snippet-chars", type=int, default=100)
    parser.add_argument(
        "--terms",
        type=str,
        default="uav,fanet,ids,intrusion,convlstm,clstm,lstm,blockchain,web3,authentication,access control,smart contract,jamming,spoofing,replay,ddos,collision avoidance",
    )
    parser.add_argument("--out", type=str, default=os.path.join("project", "artifacts", "paper_scan.json"))
    args = parser.parse_args()

    terms = [t.strip() for t in args.terms.split(",") if t.strip()]
    pdf_paths = sorted(glob.glob(os.path.join(args.papers_dir, args.glob_pat)))

    results = []
    for path in pdf_paths:
        pages, text = extract_text(path, None if args.page_limit <= 0 else args.page_limit)
        hits = find_hits(text, terms, args.snippet_chars)
        results.append(
            {
                "file": path,
                "pages": pages,
                "hits": [
                    {
                        "term": h.term,
                        "count": h.count,
                        "snippets": h.snippets,
                    }
                    for h in hits
                    if h.count > 0
                ],
            }
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    summary = []
    for r in results:
        top = sorted(r["hits"], key=lambda x: x["count"], reverse=True)[:6]
        summary.append({"file": r["file"], "top": [{"term": h["term"], "count": h["count"]} for h in top]})

    print(json.dumps({"files": len(results), "summary": summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

