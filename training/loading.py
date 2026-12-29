"""Number plates and dispatch orders for the truck loading check.

Plate rules are those of the tablet app (IndianPlate.kt, AnprLogic.kt). Orders come from the newest .xlsx or .csv in
WORK/orders with at least a vehicle number and a quantity per line.
"""
import datetime as dt
import re
import threading
from collections import Counter

import stock_check as sheets

STATES = set("AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TG TN TR TS UA UK UP WB".split())
TO_DIGIT = dict(zip("OQDILZASGTB", "00011245678"))
TO_LETTER = dict(zip("0124568", "OIZASGB"))
COLUMNS = {
    "vehicle": ["VEHICLENO", "VEHICLENUMBER", "VEHICLE", "TRUCKNO", "TRUCKNUMBER", "TRUCK", "LORRYNO", "REGNO", "REGISTRATIONNO"],
    "qty": ["REELS", "NOOFREELS", "BAGS", "NOOFBAGS", "PIECES", "PCS", "NOS", "PACKAGES", "NOOFPACKAGES", "COUNT", "QTY", "QUANTITY"],
    "item": ["OBJECT", "ITEM", "ITEMNAME", "MATERIAL", "PRODUCT", "DESCRIPTION", "GOODS"],
    "order": ["ORDERNO", "DISPATCHNO", "DCNO", "CHALLANNO", "INVOICENO", "ORDER", "DOCUMENTNO"],
    "date": ["DISPATCHDATE", "LOADINGDATE", "DATE", "ORDERDATE", "INVOICEDATE"],
}


def fit(s, pattern):
    """(text, corrections) with look-alikes corrected to fit L(etter)/D(igit), or None."""
    out, fixes = "", 0
    for c, p in zip(s, pattern):
        ok = c.isdigit() if p == "D" else c.isalpha()
        v = c if ok else (TO_DIGIT if p == "D" else TO_LETTER).get(c)
        fixes += not ok
        if v is None or fixes > 2:
            return None
        out += v
    return out, fixes


def parse_plate(raw):
    """(plate, corrections) if the whole text is an Indian number plate, else None."""
    s = re.sub(r"[^A-Z0-9]", "", raw.upper())
    found = []
    for s in {s, s.removeprefix("IND")}:
        for rto in (1, 2):
            for series in range(4):
                # The number must start with a real digit, or a cut-off reading would become another valid plate.
                if len(s) != 6 + rto + series or not s[-4].isdigit() or not (r := fit(s, "LL" + "D" * rto + "L" * series + "DDDD")):
                    continue
                t, fixes = r
                district, letters = int(t[2:2 + rto]), t[2 + rto:-4]
                if t[:2] not in STATES or not district or t.endswith("0000") or set(letters) & set("IO") or (not series and fixes):
                    continue
                found.append((t[:2] + (str(district) if t[:2] == "DL" else f"{district:02d}") + letters + t[-4:], fixes))
        if len(s) in (9, 10) and (r := fit(s, "DDLLDDDD" + "L" * (len(s) - 8))) and r[0][2:4] == "BH" and int(r[0][:2]) >= 21 and r[0][4:8] != "0000":
            found.append(r)
    return min(found, key=lambda f: f[1], default=None)


def find_plate(lines):
    """The best plate in [(text, confidence, four corners)], also trying two-row plates and rows read in pieces."""
    boxes = [(t, min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)) for t, _, q in lines]
    texts = [b[0] for b in boxes]
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes):
            ha, hb = a[4] - a[2], b[4] - b[2]
            h = max(ha, hb)
            if i == j or h <= 0 or min(ha, hb) < h / 2:
                continue
            stacked = b[2] > a[2] and min(a[3], b[3]) > max(a[1], b[1]) and -0.5 * h <= b[2] - a[4] <= 0.8 * h
            beside = b[1] > a[1] and min(a[4], b[4]) - max(a[2], b[2]) > 0.5 * h and -0.5 * h <= b[1] - a[3] <= 1.5 * h
            if stacked or beside:
                texts.append(a[0] + b[0])
    best = min(filter(None, map(parse_plate, texts)), key=lambda f: f[1], default=None)
    return best and best[0]


class Votes:
    """Accepts a plate only when several pictures of the same vehicle agree."""

    def __init__(self, least=3, share=0.7):
        self.least, self.share = least, share
        self.votes, self.plate, self.tries = {}, {}, Counter()
        self.lock = threading.Lock()               # plates are read beside the detector

    def add(self, tid, plate):
        """Returns the plate at the moment it is accepted."""
        with self.lock:
            self.tries[tid] += 1
            if not plate or tid in self.plate:
                return None
            v = self.votes.setdefault(tid, Counter())
            v[plate] += 1
            best, n = v.most_common(1)[0]
            if n < self.least or n < self.share * sum(v.values()):
                return None
            self.plate[tid] = best
            return best

    def forget(self, live):
        with self.lock:
            for d in (self.votes, self.plate, self.tries):
                for tid in [t for t in d if t not in live]:
                    del d[tid]


def plate_text(v):
    p = parse_plate(sheets.text(v))
    return p[0] if p else sheets.plain(v)


def read_orders(path):
    """[{vehicle, item, qty, order, date}]"""
    best = sheets.find_table(path, COLUMNS, ("vehicle", "qty"))
    if not best:
        raise ValueError(f"{path.name}: no columns for the vehicle number and the quantity were recognised. Name them 'Vehicle No' and 'Qty'.")
    cols, rows, head = best
    out = []
    for row in rows[head + 1:]:
        cell = lambda f: row[cols[f]] if f in cols and cols[f] < len(row) else None
        n, vehicle = sheets.number(cell("qty")), plate_text(cell("vehicle"))
        if vehicle and n and any(c.isdigit() for c in vehicle):
            out.append({"vehicle": vehicle, "item": sheets.text(cell("item")), "qty": round(n), "order": sheets.text(cell("order")), "date": sheets.day(cell("date"))})
    return out


def object_of(item, names):
    """The detector's name for an order's item: "PAPER REELS 120 GSM" -> "paper reel"."""
    t = sheets.plain(item)
    return max((n for n in names if sheets.plain(n) in t), key=len, default=None)


def verdict(plate, loaded, orders, names, today, has_line=True):
    """(verdict, explanation) for everything loaded today on one truck. loaded: Counter of goods, out subtracted."""
    total = sum(loaded.values())
    counted = ", ".join(f"{k} {v}" for k, v in sorted(loaded.items()) if v) or "nothing"
    if not has_line:
        return "NOT COUNTED", "no counting line is drawn for this camera"
    if not plate:
        return "PLATE NOT READ", f"counted {counted}"
    mine = [o for o in orders if o["vehicle"] == plate and o["date"] in (None, today)]
    if not mine:
        return "NO ORDER", f"counted {counted}, but there is no order for {plate}" + (" today" if any(o["vehicle"] == plate for o in orders) else "")
    want = Counter()
    for o in mine:
        want[object_of(o["item"], names)] += o["qty"]
    ref = ", ".join(sorted({o["order"] for o in mine if o["order"]}))
    ref = f" (order {ref})" if ref else ""
    if None in want:                                       # the order uses names the camera does not know: totals only
        diff = {"": total - sum(want.values())}
        wanted = str(sum(want.values()))
    else:
        diff = {k: loaded[k] - want[k] for k in set(want) | {k for k, v in loaded.items() if v}}
        wanted = ", ".join(f"{k} {v}" for k, v in sorted(want.items()))
    text = f"ordered {wanted}, counted {counted}{ref}"
    wrong = [f"{k or 'total'} {'short' if d < 0 else 'extra'} by {abs(d)}" for k, d in sorted(diff.items()) if d]
    if not wrong:
        return "OK", text
    return "SHORT" if any(d < 0 for d in diff.values()) else "EXTRA", "; ".join(wrong) + ". " + text


def day_start(now=None):
    return dt.datetime.combine((now or dt.datetime.now()).date(), dt.time()).timestamp() * 1000
