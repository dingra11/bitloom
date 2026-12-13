"""Select a frozen holdout without scoring or seeing any model predictions."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent
N_ARC = 400
N_WIKI = 64
PRIOR_HASH = "3bf4f7b2bdac31af6c5129f6cbc72edb1a17abe67d021dfd6f99170c7266321b"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(text):
    return " ".join(text.casefold().split())


def choose(arc, training, previous_ids, wiki_validation, wiki_excluded,
           n_arc=N_ARC, n_wiki=N_WIKI):
    """Exclude all ARC training stems and earlier IDs and normalized stems.
    Use unseen validation paragraphs, excluding prefixes in WikiText train/test.
    """
    old = set(previous_ids)
    excluded = {normalized(row['question']) for row in training}
    excluded.update(normalized(r['question']) for r in arc if r['id'] in old)
    selected, seen = [], set()
    for row in sorted(arc, key=lambda r:sha("sf-final-v1/"+str(r["id"]))):
        opt = row["choices"]
        stem = normalized(row["question"])
        if (row["id"] in old or row["id"] in seen or stem in excluded or
                len(opt["text"]) != 4 or len(set(opt["label"])) != 4 or
                row["answerKey"] not in opt["label"]):
            continue
        gold = "ABCD"[opt["label"].index(row["answerKey"])]
        selected.append([row["id"], row["question"], opt["text"], gold])
        excluded.add(stem)
        seen.add(row["id"])
        if len(selected) == n_arc:
            break
    def prefix(s):
        return normalized(s)[:320]
    blocked = {prefix(t) for t in wiki_excluded}
    wiki = []
    for text in sorted((t.strip() for t in wiki_validation if len(t.strip()) >= 640),
                       key=lambda s:sha("sf-final-v1/"+s)):
        if prefix(text) not in blocked:
            wiki.append(text)
            blocked.add(prefix(text))
        if len(wiki) == n_wiki:
            break
    if len(selected) != n_arc or len(wiki) != n_wiki:
        raise ValueError(f"Insufficient holdout data: {len(selected)}, {len(wiki)}")
    return dict(arc=selected, wiki=wiki)


def prepare():
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import read_table
    expected = json.loads((ROOT/'hashes.json').read_text())
    observed = {}
    def read(repo, subset, split):
        name = f"{subset}/{split}-00000-of-00001.parquet"
        path = Path(hf_hub_download(repo,name,repo_type="dataset"))
        key = repo + "/" + name
        observed[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        if key in expected and observed[key] != expected[key]:
            raise RuntimeError("Dataset changed: " + key)
        return read_table(path).to_pylist()
    def wiki(split):
        return [row["text"] for row in read("Salesforce/wikitext","wikitext-2-raw-v1",split)]
    prev = (ROOT/'used_ids.json').read_text()
    if sha(prev) != PRIOR_HASH:
        raise RuntimeError("Wrong exclusion set")
    test = read("allenai/ai2_arc","ARC-Easy","test")
    if not set(json.loads(prev)).issubset({r['id'] for r in test}):
        raise RuntimeError("Unknown earlier test IDs")
    data = choose(test,read("allenai/ai2_arc","ARC-Easy","train"),json.loads(prev),
                  wiki('validation'),wiki('train') + wiki('test'))
    return data, observed
