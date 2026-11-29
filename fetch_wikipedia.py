"""Download Lithuanian Wikipedia articles (+ the English version when it exists).
Stores page id, revision id and URL for provenance. Text is CC BY-SA 4.0.
Titles that don't exist are printed as 'missing:' -- fix or drop them."""
import json, time, requests
from config import DATA

# Lithuanian history, places and people. Names are heavily inflected in running
# text (Vilnius / Vilniaus / Vilniuje / Vilnių), which is the point of the study.
SEEDS_LT = [
    "Vilnius", "Kaunas", "Klaipėda", "Šiauliai", "Panevėžys", "Trakai", "Kernavė",
    "Palanga", "Nida", "Kuršių nerija", "Birštonas", "Druskininkai",
    "Mindaugas", "Gediminas", "Algirdas", "Jogaila", "Vytautas Didysis",
    "Žalgirio mūšis", "Lietuvos Didžioji Kunigaikštystė", "Lenkijos ir Lietuvos unija",
    "Lietuvos Statutas", "Vilniaus universitetas", "Vilniaus Gedimino pilis",
    "Trakų salos pilis", "Aukštaitija", "Žemaitija", "Dzūkija", "Suvalkija",
    "Antanas Smetona", "Vasario 16-osios Aktas", "Kovo 11-osios Aktas",
    "Baltijos kelias", "Sausio 13-oji", "Vytautas Landsbergis",
    "Jonas Basanavičius", "Vincas Kudirka", "Maironis", "Mikalojus Konstantinas Čiurlionis",
    "Jonas Mekas", "Romain Gary", "Česlovas Milošas", "Žemaičių krikštas",
    "Lietuvos krikštas", "Kryžių kalnas", "Vilniaus Katedra", "Lukiškių aikštė",
    "Nemunas", "Neris", "Baltijos jūra", "Lietuvos gamta", "Lietuvos istorija",
    "Lietuvos ekonomika", "Euro įvedimas Lietuvoje", "Lietuvos narystė NATO",
    "Lietuvos narystė Europos Sąjungoje", "Lietuvos Respublikos Seimas",
    "Lietuvos Respublikos Prezidentas", "Kauno tvirtovė", "Devintasis fortas",
    "Vilniaus getas", "Lietuvių kalba", "Lietuvos krepšinis", "Arvydas Sabonis",
]
HEADERS = {"User-Agent": "llm-course-rag-project/0.1 (rag project; contact: justas.kundrotas@mif.stud.vu.lt)"}
session = requests.Session()
session.headers.update(HEADERS)
STATE = DATA / "fetch_state.json"   # progress file so reruns resume

def get_json(lang, params, tries=6):
    for attempt in range(tries):
        r = session.get(f"https://{lang}.wikipedia.org/w/api.php", params=params, timeout=30)
        if r.status_code == 429 or r.status_code >= 500:
            try:
                wait = float(r.headers.get("Retry-After") or 5 * 2 ** attempt)
            except ValueError:
                wait = 5 * 2 ** attempt
            print(f"  HTTP {r.status_code}, waiting {wait:.0f}s ...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("giving up after repeated rate limiting")

def fetch(lang, title, other_lang=None):
    props = "extracts|revisions" + ("|langlinks" if other_lang else "")
    params = {"action": "query", "format": "json", "titles": title, "redirects": 1,
              "prop": props, "explaintext": 1, "exlimit": 1, "rvprop": "ids"}
    if other_lang:
        params.update({"lllang": other_lang, "lllimit": 1})
    page = next(iter(get_json(lang, params)["query"]["pages"].values()))
    if "missing" in page or not page.get("extract"):
        return None, None
    link = (page.get("langlinks") or [{}])[0].get("*")
    doc = {"doc_id": f"{lang}:{page['pageid']}", "lang": lang, "title": page["title"],
           "pageid": page["pageid"], "revid": page["revisions"][0]["revid"],
           "url": f"https://{lang}.wikipedia.org/?curid={page['pageid']}",
           "license": "CC BY-SA 4.0", "text": page["extract"]}
    return doc, link

def main():
    state = json.load(open(STATE, encoding="utf-8")) if STATE.exists() else {}
    for t in SEEDS_LT:
        if t in state:
            continue                      # already fetched on an earlier run
        lt, en_title = fetch("lt", t, other_lang="en")
        entry = {"docs": [], "pair": None}
        if lt is None:
            print("missing:", t)
        else:
            entry["docs"].append(lt)
            if en_title:
                time.sleep(1)
                en, _ = fetch("en", en_title)
                if en:
                    entry["docs"].append(en)
                    entry["pair"] = {"lt": lt["title"], "en": en["title"]}
            print("ok:", t)
        state[t] = entry
        json.dump(state, open(STATE, "w", encoding="utf-8"), ensure_ascii=False)
        time.sleep(1.5)

    docs = [d for e in state.values() for d in e["docs"]]
    pairs = [e["pair"] for e in state.values() if e["pair"]]
    with open(DATA / "raw_docs.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    json.dump(pairs, open(DATA / "lt_en_pairs.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"saved {len(docs)} docs ({len(pairs)} LT/EN pairs)")

if __name__ == "__main__":
    main()