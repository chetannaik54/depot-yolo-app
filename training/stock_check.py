"""Compare the reel tags that were photographed with the stock list from Excel or an ERP.

  python stock_check.py WORK      newest .xlsx or .csv in WORK/stock  against  WORK/tags/results/tags.csv

part-used*.csv files in WORK/stock, made with part_used.html, are compared with the balance in the list.

Writes WORK/stock/results/stock_check.xlsx: a summary, every reel with its status, and the oldest reels first.
"Not seen" only means that no readable tag was photographed; it is not proof that a reel is missing.
"""
import csv
import datetime as dt
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

OLD_DAYS = 90
# field: names a stock list may use for it. The first name found wins, so put the most exact ones first.
COLUMNS = {
    "reel_no": ["REELNO", "REELNUMBER", "REELID", "ROLLNO", "ROLLNUMBER", "ROLLID", "REEL", "BATCHNO", "BATCH", "SERIALNO", "BARCODE"],
    "balance": ["BALANCE", "BALANCEKGS", "BALANCEKG", "BALANCEWEIGHT", "BALANCEWT", "BALANCEQTY", "CLOSINGSTOCK", "CLOSINGQTY", "CURRENTSTOCK", "CURRENTWEIGHT", "STOCKKGS", "STOCKQTY", "STOCK", "AVAILABLEQTY"],
    "kgs": ["NETWEIGHT", "NETWEIGHTKG", "NETWEIGHTKGS", "NETWT", "REELWEIGHT", "REELWT", "ORIGINALWEIGHT", "WEIGHT", "WEIGHTKG", "WEIGHTKGS", "WT", "KGS", "KG", "QTY", "QUANTITY", "QTYKGS", "QTYKG"],
    "gsm": ["GSM"], "bf": ["BF", "BURSTFACTOR"],
    "size": ["SIZE", "SIZEMM", "SIZECM", "SIZEINCH", "DECKLE", "DECKLESIZE", "WIDTH", "WIDTHMM", "REELSIZE"],
    "date": ["RECEIVEDDATE", "RECEIPTDATE", "INWARDDATE", "GRNDATE", "DATERECEIVED", "INDATE", "DATE", "DOCUMENTDATE"],
    "place": ["LOCATION", "PLACE", "BIN", "RACK", "BAY", "ZONE", "GODOWN", "WAREHOUSE", "STORAGELOCATION"],
}
CONFUSED = str.maketrans("OQDILZSBG", "000112586")        # letters and digits that look alike on a print


def plain(s):
    return re.sub(r"[^A-Z0-9]", "", str(s if s is not None else "").upper())


def text(v):
    """A cell as text. Excel hands over a reel number like 256234 as 256234.0."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return "" if v is None else str(v).strip()


def number(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*[A-Za-z\"']*\.?", re.sub(r"(?<=\d),(?=\d)", "", text(v)))
    return float(m[1]) if m else None


def day(v):
    """Dates as written in India: day first."""
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    t = re.sub(r"[\sT]\d{1,2}:.*", "", text(v)).strip()
    for form in ("%Y-%m-%d", "%d-%m-%Y", "%d-%m-%y", "%d-%b-%Y", "%d-%b-%y", "%d-%B-%Y"):
        try:
            return dt.datetime.strptime(re.sub(r"[/. ]+", "-", t), form).date()
        except ValueError:
            pass
    return None


def read_tables(path):
    """Every sheet of the file, as (name, rows)."""
    if path.suffix.lower() == ".csv":
        raw = path.read_bytes()
        for coding in ("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252"):
            try:
                content = raw.decode(coding)
                break
            except UnicodeDecodeError:
                content = raw.decode("latin-1")
        head = content[:5000]
        return [("", list(csv.reader(content.splitlines(), delimiter=max(",;\t|", key=head.count))))]
    import openpyxl
    book = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        return [(s.title, [list(r) for r in s.iter_rows(values_only=True)]) for s in book.worksheets]
    finally:
        book.close()


def columns_of(row, columns=COLUMNS):
    """{field: column number} for a possible heading row."""
    names = [re.sub(r"(INMM|INCM|INKGS|INKG|ININCH)$", "", plain(c)) for c in row]
    out = {}
    for field, known in columns.items():
        hit = next((names.index(k) for k in known if k in names), None)
        if hit is not None and hit not in out.values():
            out[field] = hit
    return out


def find_table(path, columns, must):
    """(columns, rows, number of the heading row) of the sheet that fits best, or None."""
    best = None
    for _, rows in read_tables(path):
        for i, row in enumerate(rows[:30]):
            cols = columns_of(row, columns)
            if all(m in cols for m in must) and len(cols) >= 2 and (best is None or len(cols) > len(best[0])):
                best = (cols, rows, i)
    return best


def read_stock(path):
    """(reels in the list, {field: heading}) from the sheet that looks most like a reel list."""
    best = find_table(path, COLUMNS, ("reel_no",))
    if not best:
        heads = next((r for _, rows in read_tables(path) for r in rows if sum(bool(text(c)) for c in r) >= 2), [])
        raise SystemExit(f"No column with reel numbers was recognised in {path.name}.\nHeadings found: {', '.join(text(c) for c in heads if text(c)) or 'none'}\n"
                         "Rename the heading of that column to 'Reel No' (and others to Weight, GSM, Size, Date, Location) and save it again.")
    cols, rows, head = best
    reels = []
    for row in rows[head + 1:]:
        cell = lambda f: row[cols[f]] if f in cols and cols[f] < len(row) else None
        no = text(cell("reel_no"))
        if not any(c.isdigit() for c in no):                # empty lines and totals
            continue
        reels.append({"reel_no": no, "place": text(cell("place")), "date": day(cell("date")), **{f: number(cell(f)) for f in ("balance", "kgs", "gsm", "bf", "size")}})
    if not reels:
        raise SystemExit(f"{path.name} has headings but no reels below them.")
    return reels, {f: text(rows[head][c]) for f, c in cols.items()}


def read_tags(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [{"reel_no": r["reel_no"], "kgs": number(r["kgs"]), "gsm": number(r["gsm"]), "size": number(r["size_mm"]), "bf": number(r["bf"]), "date": day(r["date"]),
             "sure": r["status"] == "OK", "weight_ok": "weight" not in r["status"] and "missing" not in r["status"], "source": r["first seen in"], "picture": r["picture"]} for r in rows]


def close(a, b, share=0.01, least=0.0):
    return abs(a - b) <= max(least, share * abs(b))


def same_size(listed, tag_mm):
    return any(close(listed * unit, tag_mm) for unit in (1, 10, 25.4))        # list in mm, cm or inch


def same_weight(listed, tag_kg):
    return any(close(listed * unit, tag_kg, least=1.5) for unit in (1, 1000))  # kg or tonnes


def compare(reel, tag):
    """(differences, notes) between a listed reel and its tag."""
    diff, notes = [], []
    if reel["gsm"] and tag["gsm"] and not close(reel["gsm"], tag["gsm"], 0.001):
        diff.append(f"GSM: list {reel['gsm']:g}, tag {tag['gsm']:g}")
    if reel["size"] and tag["size"] and not same_size(reel["size"], tag["size"]):
        diff.append(f"size: list {reel['size']:g}, tag {tag['size']:g} mm")
    if reel["bf"] and tag["bf"] and not close(reel["bf"], tag["bf"], 0.001):
        diff.append(f"BF: list {reel['bf']:g}, tag {tag['bf']:g}")
    if reel["kgs"] and tag["kgs"] and not same_weight(reel["kgs"], tag["kgs"]):
        hint = " (part used?)" if reel["kgs"] < tag["kgs"] and not reel["balance"] else ""
        diff.append(f"weight: list {reel['kgs']:g}, tag {tag['kgs']:g}{hint}")
    if reel["balance"] and reel["balance"] != reel["kgs"] and tag["kgs"] and not same_weight(reel["balance"], tag["kgs"]):
        if reel["balance"] < tag["kgs"]:
            notes.append(f"part used: {reel['balance']:g} of {tag['kgs']:g} kg left according to the list")
        else:
            diff.append(f"balance {reel['balance']:g} is more than the tag's {tag['kgs']:g} kg")
    return diff, notes


def nearly(a, b):
    """The same number apart from look-alike characters, one wrong character, or missing letters in front."""
    a, b = plain(a), plain(b)
    if min(len(a), len(b)) < 4:
        return False
    return (a.translate(CONFUSED) == b.translate(CONFUSED) or len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
            or a.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ0") == b.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ0") != "")


def agrees(reel, tag):
    """Enough other numbers agree to believe that a slightly different reel number is a misreading."""
    if compare(reel, tag)[0]:
        return False
    weight = reel["kgs"] or reel["balance"]
    return bool(weight and tag["kgs"] and same_weight(weight, tag["kgs"])
                or reel["gsm"] and tag["gsm"] and reel["size"] and tag["size"])


def used_up(reel):
    return reel["balance"] is not None and reel["balance"] <= 0


def read_measured(folder):
    """{reel: kg} from the part-used lists; the newest measurement of a reel counts."""
    out = {}
    for p in sorted(folder.glob("[Pp]art-used*.csv"), key=lambda p: p.stat().st_mtime):
        for _, rows in read_tables(p):
            out.update({plain(r[0]): kg for r in rows if len(r) > 1 and plain(r[0]) and (kg := number(r[1]))})
    return out


def check(reels, tags, today, measured={}):
    """One row per reel: status, what is known, and what to do."""
    listed = defaultdict(list)
    for r in reels:
        listed[plain(r["reel_no"])].append(r)
    first = {n: rs[0] for n, rs in listed.items()}
    match, left = {}, []
    for t in tags:
        n = plain(t["reel_no"])
        if n and n in first and n not in match:
            match[n] = (t, "")
        else:
            left.append(t)
    # Doubtful pairs only if there is exactly one candidate on both sides.
    options = {i: [n for n, r in first.items() if n not in match and t["reel_no"] and nearly(n, t["reel_no"]) and agrees(r, t)] for i, t in enumerate(left)}
    times = Counter(n for ns in options.values() for n in ns)
    unlisted = []
    for i, t in enumerate(left):
        if len(options[i]) == 1 and times[options[i][0]] == 1:
            match[options[i][0]] = (t, f"tag was read as {t['reel_no']}")
        else:
            unlisted.append(t)
    places = {plain(r["place"]) for r in reels if r["place"]}
    rows = []
    for n, r in first.items():
        t, doubt = match.get(n, (None, ""))
        why, status = [], "OK"
        if t is None:
            if used_up(r) and n not in measured:
                continue
            status = "NOT SEEN"
        else:
            diff, notes = compare(r, t) if not used_up(r) else ([], [])
            why += notes
            folder = t["source"].split("/")[0] if "/" in t["source"] else ""
            if folder and r["place"] and plain(folder) in places and plain(folder) != plain(r["place"]):
                diff.append(f"place: list {r['place']}, seen in {folder}")
            if used_up(r):
                status = "DIFFERENT"
                why.append("the list says it is used up")
            elif diff and not t["weight_ok"]:
                status = "CHECK TAG"
                why += diff + ["the tag was not read reliably"]
            elif diff:
                status, why = "DIFFERENT", diff + why
            if doubt:
                status = "CHECK TAG" if status == "OK" else status
                why.append(doubt)
        kg, now = measured.get(n), r["balance"] if r["balance"] is not None else r["kgs"]
        if kg and now is not None:
            now = now * 1000 if 0 < now < 20 else now      # a list in tonnes
            if abs(kg - now) > max(20, 0.15 * max(kg, now)):
                status = "DIFFERENT"
                why.insert(0, f"measured about {kg:g} kg left, the list says {now:g}")
            else:
                why.append(f"measured about {kg:g} kg left, which fits")
        if len(listed[n]) > 1:
            status = "DIFFERENT" if status == "OK" else status
            why.append(f"{len(listed[n])} times in the list")
        since = r["date"] or (t and t["date"])
        rows.append({"listed": True, "status": status, "reel_no": r["reel_no"], "why": "; ".join(why), "place": r["place"], "kgs": r["balance"] or r["kgs"] or (t and t["kgs"]), "gsm": r["gsm"] or (t and t["gsm"]),
                     "size": r["size"] or (t and t["size"]), "date": since, "days": (today - since).days if since else None, "source": t["source"] if t else "", "picture": t["picture"] if t else ""})
    for t in unlisted:
        same = t["reel_no"] and plain(t["reel_no"]) in first
        status, why = ("CHECK TAG", "a second tag with this number") if same else ("NOT IN LIST", "") if t["reel_no"] and t["sure"] else ("CHECK TAG", "not in the list, or not read correctly" if t["reel_no"] else "reel number not readable")
        rows.append({"listed": False, "status": status, "reel_no": t["reel_no"], "why": why, "place": "", "kgs": t["kgs"], "gsm": t["gsm"], "size": t["size"], "date": t["date"],
                     "days": (today - t["date"]).days if t["date"] else None, "source": t["source"], "picture": t["picture"]})
    order = ["DIFFERENT", "NOT IN LIST", "CHECK TAG", "NOT SEEN", "OK"]
    return sorted(rows, key=lambda r: (order.index(r["status"]), plain(r["reel_no"])))


MEANING = {
    "OK": "Seen, and the tag agrees with the list",
    "DIFFERENT": "Seen, but the list says something else. See the reason",
    "NOT IN LIST": "The tag is clear, but the reel is not in the list",
    "CHECK TAG": "Look at the tag's picture (tags/results/tags.html)",
    "NOT SEEN": "In the list, but no readable tag was photographed. Not proof that it is missing",
}
COLOUR = {"OK": "D8F0E3", "DIFFERENT": "F9D6D2", "NOT IN LIST": "FBE3C4", "CHECK TAG": "FFF3C4", "NOT SEEN": "E3E6EC"}
HEAD = {"status": "Status", "reel_no": "Reel No", "why": "Reason", "place": "Location in list", "kgs": "Weight kg", "gsm": "GSM", "size": "Size", "date": "Since", "days": "Days in stock", "source": "Seen in photo", "picture": "Tag picture"}


def summary(rows, reels):
    count = Counter(r["status"] for r in rows)
    in_stock = len({plain(r["reel_no"]) for r in reels if not used_up(r)})
    old = sum(1 for r in rows if (r["days"] or 0) > OLD_DAYS and r["listed"])
    return [("Reels in the list", in_stock), *((s, count[s]) for s in MEANING), (f"Older than {OLD_DAYS} days", old)]


def write(rows, reels, path, source, today):
    import openpyxl
    from openpyxl.styles import Font, PatternFill
    book = openpyxl.Workbook()
    s = book.active
    s.title = "Summary"
    s["A1"], s["A1"].font = "Reel stock check", Font(bold=True, size=14)
    s.append([f"{today:%d-%m-%Y}, list: {source}"])
    s.append([])
    for name, n in summary(rows, reels):
        s.append([name, n, MEANING.get(name, "")])
        if name in COLOUR:
            s.cell(s.max_row, 1).fill = PatternFill("solid", fgColor=COLOUR[name])
    for c, w in zip("ABC", (28, 10, 80)):
        s.column_dimensions[c].width = w
    oldest = sorted((r for r in rows if r["days"] is not None and r["listed"]), key=lambda r: -r["days"])
    for title, part in (("All reels", rows), ("Use first", oldest)):
        s = book.create_sheet(title)
        for i, h in enumerate(HEAD.values(), 1):
            s.cell(1, i, h).font = Font(bold=True)
        for n, r in enumerate(part, 2):
            for i, f in enumerate(HEAD, 1):
                c = s.cell(n, i)
                c.value = r[f]
                if isinstance(r[f], str):
                    c.data_type = "s"                       # never run text from the list or a tag as a formula
                if f == "date":
                    c.number_format = "dd-mm-yyyy"
            s.cell(n, 1).fill = PatternFill("solid", fgColor=COLOUR[r["status"]])
        for c, w in zip("ABCDEFGHIJK", (14, 16, 60, 18, 11, 8, 8, 12, 14, 34, 14)):
            s.column_dimensions[c].width = w
        s.freeze_panes = "C2"
        s.auto_filter.ref = s.dimensions
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def newest_list(folder):
    files = [p for p in folder.glob("*") if p.suffix.lower() in (".xlsx", ".xlsm", ".csv") and not p.name.lower().startswith(("~$", ".", "part-used"))] if folder.exists() else []
    return max(files, key=lambda p: p.stat().st_mtime, default=None)


def main():
    work = Path(sys.argv[1])
    source, tags = newest_list(work / "stock"), work / "tags/results/tags.csv"
    if not source:
        old = any((work / "stock").glob("*.xls"))
        raise SystemExit("The list is an old .xls file. Open it in Excel and save it as .xlsx." if old else f"Put your stock list (.xlsx or .csv) in {work / 'stock'} first.")
    if not tags.exists():
        raise SystemExit("No reel tags have been read yet. Put photos of them in tags/ and run: bash training/server.sh tags")
    reels, used = read_stock(source)
    print(f"List: {source.name}, {len(reels)} reels. Columns used: " + ", ".join(f"{h} = {f.replace('kgs', 'weight').replace('reel_no', 'reel number')}" for f, h in used.items()))
    today = dt.date.today()
    rows, out = check(reels, read_tags(tags), today, read_measured(work / "stock")), work / "stock/results/stock_check.xlsx"
    write(rows, reels, out, source.name, today)
    totals = summary(rows, reels)
    (out.parent / "summary.txt").write_text("\n".join(f"  {name}: {n}" for name, n in totals) + "\n", encoding="utf-8")       # numbers only, for the report
    print()
    for name, n in totals:
        print(f"  {name:22} {n:5}   {MEANING.get(name, '')}".rstrip())
    print(f"\nEvery reel, with the reason: {out}")


if __name__ == "__main__":
    main()
