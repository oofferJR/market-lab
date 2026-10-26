"""Text out of PDFs and arXiv LaTeX sources with no new dependencies.

`pdf_text(path)` uses the poppler `pdftotext` binary when it is on PATH (best quality),
otherwise a minimal pure-python reader:
  * parses objects (including PDF 1.5 object streams), inflates FlateDecode streams
  * walks the page tree in order, runs the text operators (Tj TJ ' " Td TD Tm T*)
  * decodes glyphs through each font's ToUnicode CMap, else its /Differences encoding,
    else Latin-1
Limitations of the fallback (documented, by design): no encrypted PDFs, no Type3 fonts or
text inside form XObjects, CID fonts without a ToUnicode map come out as garbage (dropped),
reading order is content-stream order (fine for pdfTeX two-column papers, poor for some
Word exports), tables lose their alignment, ligatures are mapped only by glyph name.
Good enough for arXiv/SSRN/NBER/Fed papers made with LaTeX or Word; scanned PDFs (images)
yield no text at all.

`latex_text(raw)` turns an arXiv e-print (gzipped tar, gzipped single .tex, or a PDF) into
plain text: main file with \\input files inlined, comments, preamble, bibliography and
markup removed, table cells kept (that's where Sharpe ratios live).
"""
from __future__ import annotations

import gzip
import io
import re
import shutil
import subprocess
import tarfile
import zlib
from pathlib import Path

WS = b" \t\r\n\x0c\x00"
DELIM = b"()<>[]{}/%"


class Name(str):
    pass


class Kw(str):
    pass


class Ref(tuple):
    pass


# ------------------------------------------------------------------ tokenizer / parser

def _tokens(data: bytes):
    i, n = 0, len(data)
    while i < n:
        c = data[i]
        if c in WS:
            i += 1
            continue
        if c == 0x25:                                     # % comment
            j = data.find(b"\n", i)
            i = n if j < 0 else j + 1
            continue
        if c == 0x2F:                                     # /Name
            j = i + 1
            while j < n and data[j] not in WS and data[j] not in DELIM:
                j += 1
            raw = data[i + 1:j]
            raw = re.sub(rb"#([0-9A-Fa-f]{2})", lambda m: bytes([int(m.group(1), 16)]), raw)
            yield Name(raw.decode("latin-1"))
            i = j
            continue
        if c == 0x28:                                     # (literal string)
            depth, j, out = 1, i + 1, bytearray()
            while j < n and depth:
                ch = data[j]
                if ch == 0x5C:                            # backslash escape
                    j += 1
                    if j >= n:
                        break
                    e = data[j]
                    if e in b"nrtbf":
                        out += {0x6E: b"\n", 0x72: b"\r", 0x74: b"\t", 0x62: b"\b", 0x66: b"\f"}[e]
                    elif 0x30 <= e <= 0x37:
                        k = j
                        while k < n and k < j + 3 and 0x30 <= data[k] <= 0x37:
                            k += 1
                        out.append(int(data[j:k], 8) & 0xFF)
                        j = k - 1
                    elif e in b"\r\n":
                        if e == 0x0D and j + 1 < n and data[j + 1] == 0x0A:
                            j += 1
                    else:
                        out.append(e)
                elif ch == 0x28:
                    depth += 1
                    out.append(ch)
                elif ch == 0x29:
                    depth -= 1
                    if depth:
                        out.append(ch)
                else:
                    out.append(ch)
                j += 1
            yield bytes(out)
            i = j
            continue
        if c == 0x3C:
            if i + 1 < n and data[i + 1] == 0x3C:
                yield Kw("<<")
                i += 2
                continue
            j = data.find(b">", i)
            j = n if j < 0 else j
            hx = re.sub(rb"[^0-9A-Fa-f]", b"", data[i + 1:j])
            if len(hx) % 2:
                hx += b"0"
            yield bytes.fromhex(hx.decode())
            i = j + 1
            continue
        if c == 0x3E:
            if i + 1 < n and data[i + 1] == 0x3E:
                yield Kw(">>")
                i += 2
            else:
                i += 1
            continue
        if c in b"[]{}":
            yield Kw(chr(c))
            i += 1
            continue
        j = i
        while j < n and data[j] not in WS and data[j] not in DELIM:
            j += 1
        tok = data[i:j]
        i = j if j > i else i + 1
        try:
            yield float(tok) if (b"." in tok or b"e" in tok.lower()) and re.fullmatch(rb"[+-]?\d*\.?\d*", tok) else int(tok)
        except ValueError:
            yield Kw(tok.decode("latin-1"))


def _parse(toks: list, i: int = 0):
    """Parse one object from a token list -> (obj, next index)."""
    t = toks[i]
    if isinstance(t, Kw):
        if t == "<<":
            d, i = {}, i + 1
            while i < len(toks) and toks[i] != ">>":
                k = toks[i]
                v, i = _parse(toks, i + 1)
                if isinstance(k, Name):
                    d[str(k)] = v
            return d, i + 1
        if t == "[":
            a, i = [], i + 1
            while i < len(toks) and toks[i] != "]":
                v, i = _parse(toks, i)
                a.append(v)
            return a, i + 1
    if isinstance(t, int) and not isinstance(t, bool) and i + 2 < len(toks) \
            and isinstance(toks[i + 1], int) and toks[i + 2] == "R":
        return Ref((t, toks[i + 1])), i + 3
    return t, i + 1


def parse_obj(data: bytes):
    toks = list(_tokens(data))
    return _parse(toks, 0)[0] if toks else None


# ------------------------------------------------------------------ document

def _inflate(raw: bytes) -> bytes:
    try:
        return zlib.decompress(raw)
    except zlib.error:
        d = zlib.decompressobj()
        try:
            return d.decompress(raw)
        except zlib.error:
            return b""


def _unpredict(data: bytes, parms) -> bytes:
    if not isinstance(parms, dict) or parms.get("Predictor", 1) < 10:
        return data
    cols = parms.get("Columns", 1) * parms.get("Colors", 1) * parms.get("BitsPerComponent", 8) // 8
    out, prev, row = bytearray(), bytearray(cols), cols + 1
    for k in range(0, len(data) - row + 1, row):
        ft, cur = data[k], bytearray(data[k + 1:k + row])
        for x in range(cols):
            a = cur[x - 1] if x else 0
            b = prev[x]
            c = prev[x - 1] if x else 0
            if ft == 1:
                cur[x] = (cur[x] + a) & 255
            elif ft == 2:
                cur[x] = (cur[x] + b) & 255
            elif ft == 3:
                cur[x] = (cur[x] + (a + b) // 2) & 255
            elif ft == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                cur[x] = (cur[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out += cur
        prev = cur
    return bytes(out)


class PDF:
    OBJ = re.compile(rb"(\d+)\s+(\d+)\s+obj\b")

    def __init__(self, data: bytes):
        self.data = data
        self.objs: dict[int, object] = {}
        self.streams: dict[int, bytes] = {}
        self._fonts: dict = {}
        self._scan()

    def _scan(self):
        d = self.data
        for m in self.OBJ.finditer(d):
            num, start = int(m.group(1)), m.end()
            end = d.find(b"endobj", start)
            if end < 0:
                end = len(d)
            body = d[start:end]
            sp = re.search(rb"\bstream\r?\n", body)
            if sp:
                head = parse_obj(body[:sp.start()])
                raw = body[sp.end():]
                ln = head.get("Length") if isinstance(head, dict) else None
                if isinstance(ln, int) and 0 < ln <= len(raw):
                    raw = raw[:ln]
                else:
                    e = raw.rfind(b"endstream")
                    raw = raw[:e] if e >= 0 else raw
                    raw = raw.rstrip(b"\r\n")
                self.objs[num] = head
                self.streams[num] = raw
            else:
                try:
                    self.objs[num] = parse_obj(body)
                except Exception:
                    continue
        for num, head in list(self.objs.items()):             # PDF 1.5 object streams
            if isinstance(head, dict) and head.get("Type") == "ObjStm":
                try:
                    self._objstm(num, head)
                except Exception:
                    pass
        self.trailer = {}
        for m in re.finditer(rb"trailer\s*(<<.*?>>)\s*startxref", d, re.S):
            t = parse_obj(m.group(1))
            if isinstance(t, dict):
                self.trailer.update(t)
        if "Root" not in self.trailer:                         # xref stream dict
            for head in self.objs.values():
                if isinstance(head, dict) and head.get("Type") == "XRef":
                    self.trailer.update(head)

    def _objstm(self, num, head):
        data = self.stream(num)
        first, n = head.get("First", 0), head.get("N", 0)
        hdr = [t for t in _tokens(data[:first])][:2 * n]
        for k in range(0, len(hdr) - 1, 2):
            onum, off = hdr[k], hdr[k + 1]
            nxt = hdr[k + 3] if k + 3 < len(hdr) else len(data) - first
            if onum not in self.objs:
                self.objs[onum] = parse_obj(data[first + off:first + nxt])

    def get(self, x):
        seen = 0
        while isinstance(x, Ref) and seen < 20:
            x = self.objs.get(x[0])
            seen += 1
        return x

    def stream(self, num) -> bytes:
        head, raw = self.objs.get(num), self.streams.get(num, b"")
        if not isinstance(head, dict):
            return raw
        filt = self.get(head.get("Filter"))
        filt = filt if isinstance(filt, list) else [filt] if filt else []
        parms = self.get(head.get("DecodeParms"))
        for k, f in enumerate(filt):
            f = self.get(f)
            if f in ("FlateDecode", "Fl"):
                raw = _inflate(raw)
                p = parms[k] if isinstance(parms, list) and k < len(parms) else parms
                raw = _unpredict(raw, self.get(p))
            else:
                return b""                                    # images / unsupported
        return raw

    @property
    def encrypted(self) -> bool:
        return "Encrypt" in self.trailer

    def pages(self):
        """[(page dict, resources)] in document order."""
        out = []

        def walk(node, res, depth=0):
            node = self.get(node)
            if not isinstance(node, dict) or depth > 50:
                return
            r = self.get(node.get("Resources")) or res
            if node.get("Type") == "Pages" or "Kids" in node:
                for k in self.get(node.get("Kids")) or []:
                    walk(k, r, depth + 1)
            else:
                out.append((node, r))
        root = self.get(self.trailer.get("Root"))
        if isinstance(root, dict):
            walk(root.get("Pages"), None)
        if not out:                                           # broken tree: every Page object
            for num in sorted(self.objs):
                o = self.objs[num]
                if isinstance(o, dict) and o.get("Type") == "Page":
                    out.append((o, self.get(o.get("Resources"))))
        return out

    def contents(self, page) -> bytes:
        c = page.get("Contents")
        refs = self.get(c) if not isinstance(c, Ref) or not isinstance(self.get(c), dict) else [c]
        if isinstance(c, Ref) and isinstance(self.get(c), list):
            refs = self.get(c)
        if isinstance(c, list):
            refs = c
        if not isinstance(refs, list):
            refs = [c]
        return b"\n".join(self.stream(r[0]) for r in refs if isinstance(r, Ref))

    def font(self, ref):
        key = ref[0] if isinstance(ref, Ref) else id(ref)
        if key not in self._fonts:
            self._fonts[key] = Font(self, self.get(ref))
        return self._fonts[key]


# ------------------------------------------------------------------ fonts

GLYPHS = {
    "space": " ", "exclam": "!", "quotedbl": '"', "numbersign": "#", "dollar": "$", "percent": "%",
    "ampersand": "&", "quoteright": "'", "quotesingle": "'", "parenleft": "(", "parenright": ")",
    "asterisk": "*", "plus": "+", "comma": ",", "hyphen": "-", "period": ".", "slash": "/",
    "colon": ":", "semicolon": ";", "less": "<", "equal": "=", "greater": ">", "question": "?",
    "at": "@", "bracketleft": "[", "backslash": "\\", "bracketright": "]", "asciicircum": "^",
    "underscore": "_", "quoteleft": "'", "braceleft": "{", "bar": "|", "braceright": "}",
    "asciitilde": "~", "endash": "-", "emdash": "-", "minus": "-", "fi": "fi", "fl": "fl", "ff": "ff",
    "ffi": "ffi", "ffl": "ffl", "quotedblleft": '"', "quotedblright": '"', "bullet": "*",
    "dotlessi": "i", "periodcentered": ".", "multiply": "x", "percent1": "%", "germandbls": "ss",
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "alpha": "α", "beta": "β", "sigma": "σ", "mu": "μ",
    "Delta": "Δ", "lessequal": "<=", "greaterequal": ">=", "plusminus": "±", "degree": "°",
}


# Base-14 metrics (AFM widths, chars 32..126) for PDFs that omit /Widths (Ghostscript output)
_TIMES = [250, 333, 408, 500, 500, 833, 778, 333, 333, 333, 500, 564, 250, 333, 250, 278] + [500] * 10 + [
    278, 278, 564, 564, 564, 444, 921, 722, 667, 667, 722, 611, 556, 722, 722, 333, 389, 722, 611, 889, 722,
    722, 556, 722, 667, 556, 611, 722, 722, 944, 722, 722, 611, 333, 278, 333, 469, 500, 333, 444, 500, 444,
    500, 444, 333, 500, 500, 278, 278, 500, 278, 778, 500, 500, 500, 500, 333, 389, 278, 500, 500, 722, 500,
    500, 444, 480, 200, 480, 541]
_HELV = [278, 278, 355, 556, 556, 889, 667, 222, 333, 333, 389, 584, 278, 333, 278, 278] + [556] * 10 + [
    278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722,
    778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 222, 556, 556, 500,
    556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500,
    500, 500, 334, 260, 334, 584]


def _base14(name: str) -> dict:
    n = (name or "").split("+")[-1].lower()
    if "courier" in n:
        return {c: 600 for c in range(32, 256)}
    table = _TIMES if ("times" in n or "roman" in n) else _HELV if ("helvetica" in n or "arial" in n) else None
    if table is None:
        return {}
    k = 1.04 if "bold" in n else 1.0
    return {32 + i: w * k for i, w in enumerate(table)}


def _glyph(name: str) -> str:
    if name in GLYPHS:
        return GLYPHS[name]
    if len(name) == 1:
        return name
    m = re.fullmatch(r"uni([0-9A-Fa-f]{4,6})", name) or re.fullmatch(r"u([0-9A-Fa-f]{4,6})", name)
    if m:
        try:
            return chr(int(m.group(1), 16))
        except ValueError:
            return ""
    base = name.split(".")[0].split("_")[0]
    return GLYPHS.get(base, base if len(base) == 1 else "")


def _cmap(data: bytes):
    """ToUnicode CMap -> ({code: str}, code byte width)."""
    m, width = {}, 1

    def u(b: bytes) -> str:
        try:
            return b.decode("utf-16-be", errors="ignore")
        except Exception:
            return ""
    cs = re.search(rb"begincodespacerange\s*<([0-9A-Fa-f]+)>", data)
    if cs:
        width = max(1, len(cs.group(1)) // 2)
    for blk in re.findall(rb"beginbfchar(.*?)endbfchar", data, re.S):
        for a, b in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]*)>", blk):
            m[int(a, 16)] = u(bytes.fromhex(b.decode()) if len(b) % 2 == 0 else b"")
    for blk in re.findall(rb"beginbfrange(.*?)endbfrange", data, re.S):
        for lo, hi, rest in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(\[[^\]]*\]|<[0-9A-Fa-f]*>)", blk):
            lo, hi = int(lo, 16), int(hi, 16)
            if hi - lo > 65535:
                continue
            if rest.startswith(b"["):
                for k, h in enumerate(re.findall(rb"<([0-9A-Fa-f]*)>", rest)):
                    if len(h) % 2 == 0:
                        m[lo + k] = u(bytes.fromhex(h.decode()))
            else:
                h = rest[1:-1]
                if len(h) % 2 or not h:
                    continue
                start = bytes.fromhex(h.decode())
                base = int.from_bytes(start, "big")
                for k in range(hi - lo + 1):
                    m[lo + k] = u((base + k).to_bytes(len(start), "big"))
    return m, width


class Font:
    def __init__(self, pdf: PDF, f):
        self.map, self.width, self.diff, self.ok, self.known = {}, 1, {}, True, False
        f = f if isinstance(f, dict) else {}
        self.type0 = f.get("Subtype") == "Type0"
        tu = f.get("ToUnicode")
        if isinstance(tu, Ref) and tu[0] in pdf.streams:
            self.map, self.width = _cmap(pdf.stream(tu[0]))
        if self.type0:
            self.width = 2
            if not self.map:
                self.ok = False                                   # CID font, no ToUnicode
        self.widths, self.dw = {}, 500
        first = pdf.get(f.get("FirstChar"))
        ws = pdf.get(f.get("Widths"))
        if isinstance(first, int) and isinstance(ws, list):
            for k, w in enumerate(ws):
                w = pdf.get(w)
                if isinstance(w, (int, float)):
                    self.widths[first + k] = w
        if not self.widths and not self.type0:
            self.widths = _base14(str(pdf.get(f.get("BaseFont")) or ""))
        if self.type0:
            desc = pdf.get(f.get("DescendantFonts"))
            d0 = pdf.get(desc[0]) if isinstance(desc, list) and desc else None
            if isinstance(d0, dict):
                self.dw = pdf.get(d0.get("DW")) or 1000
                w = pdf.get(d0.get("W")) or []
                k = 0
                while k < len(w) - 1:
                    c0, nxt = pdf.get(w[k]), pdf.get(w[k + 1])
                    if isinstance(nxt, list):
                        for j, x in enumerate(nxt):
                            x = pdf.get(x)
                            if isinstance(c0, int) and isinstance(x, (int, float)):
                                self.widths[c0 + j] = x
                        k += 2
                    elif k + 2 < len(w):
                        c1, x = nxt, pdf.get(w[k + 2])
                        if isinstance(c0, int) and isinstance(c1, int) and isinstance(x, (int, float)) and c1 - c0 < 70000:
                            for c in range(c0, c1 + 1):
                                self.widths[c] = x
                        k += 3
                    else:
                        break
        self.known = bool(self.widths)
        enc = pdf.get(f.get("Encoding"))
        if isinstance(enc, dict):
            code = 0
            for x in pdf.get(enc.get("Differences")) or []:
                if isinstance(x, int):
                    code = x
                elif isinstance(x, Name):
                    self.diff[code] = _glyph(str(x))
                    code += 1

    def advance(self, s: bytes) -> float:
        """width of the string in thousandths of an em"""
        w = self.width
        return sum(self.widths.get(int.from_bytes(s[k:k + w], "big"), self.dw) for k in range(0, len(s) - w + 1, w))

    def decode(self, s: bytes) -> str:
        if not self.ok:
            return ""
        out = []
        w = self.width
        for k in range(0, len(s) - w + 1, w):
            c = int.from_bytes(s[k:k + w], "big")
            if c in self.map:
                out.append(self.map[c])
            elif c in self.diff:
                out.append(self.diff[c])
            elif w == 1:
                ch = chr(c)
                out.append(ch if (32 <= c < 127 or c >= 160) else {12: "fi", 13: "fl", 11: "ff", 14: "ffi", 15: "ffl"}.get(c, ""))
        return "".join(out)


# ------------------------------------------------------------------ text operators

def _page_text(pdf: PDF, page, res) -> str:
    """Run the text operators, tracking the pen position (user space) so a gap between two
    pieces of text on one line becomes a space and a change of baseline a newline."""
    data = pdf.contents(page)
    if not data:
        return ""
    data = re.sub(rb"\bBI\b.*?\bID\b.*?\bEI\b", b" ", data, flags=re.S)   # inline images
    fonts = pdf.get((res or {}).get("Font")) if isinstance(res, dict) else None
    fonts = fonts if isinstance(fonts, dict) else {}
    out, ops = [], []
    st = {"font": Font(pdf, {}), "size": 10.0, "a": 1.0, "lx": 0.0, "ly": 0.0, "x": 0.0, "y": None, "lead": 0.0}
    toks = list(_tokens(data))
    i = 0

    def move(nx, ny):
        """pen jumps to (nx, ny): newline if the baseline changed, space if there is a gap"""
        em = abs(st["size"] * st["a"]) or 1.0
        if st["y"] is not None and out:
            if abs(ny - st["y"]) > 0.3 * em:
                out.append("\n")
            elif (st["font"].known and nx - st["x"] > 0.12 * em) or nx < st["x"] - 2 * em:
                out.append(" ")
        st["x"], st["y"] = nx, ny

    def show(b: bytes):
        f = st["font"]
        txt = f.decode(b)
        if txt:
            out.append(txt)
        st["x"] += f.advance(b) / 1000.0 * st["size"] * st["a"]

    while i < len(toks):
        t = toks[i]
        if isinstance(t, Kw) and t in ("[", "<<"):
            v, i = _parse(toks, i)
            ops.append(v)
            continue
        if not isinstance(t, Kw):
            ops.append(t)
            i += 1
            continue
        op = str(t)
        num = [o for o in ops if isinstance(o, (int, float))]
        if op == "Tf" and len(ops) >= 2 and isinstance(ops[-2], Name):
            ref = fonts.get(str(ops[-2]))
            st["font"] = pdf.font(ref) if ref is not None else Font(pdf, {})
            if isinstance(ops[-1], (int, float)):
                st["size"] = float(ops[-1])
        elif op == "TL" and num:
            st["lead"] = float(num[-1])
        elif op == "BT":
            st.update(a=1.0, lx=0.0, ly=0.0)
            move(0.0, 0.0) if st["y"] is None else None
        elif op in ("Td", "TD") and len(num) >= 2:
            tx, ty = num[-2], num[-1]
            if op == "TD":
                st["lead"] = -ty
            st["lx"] += tx * st["a"]
            st["ly"] += ty * st["a"]
            move(st["lx"], st["ly"])
        elif op == "Tm" and len(num) >= 6:
            st["a"] = float(num[-6]) or 1.0
            st["lx"], st["ly"] = float(num[-2]), float(num[-1])
            move(st["lx"], st["ly"])
        elif op == "T*":
            st["ly"] -= st["lead"] * st["a"]
            move(st["lx"], st["ly"])
        elif op == "Tj" and ops and isinstance(ops[-1], bytes):
            show(ops[-1])
        elif op in ("'", '"') and ops and isinstance(ops[-1], bytes):
            st["ly"] -= st["lead"] * st["a"]
            move(st["lx"], st["ly"])
            show(ops[-1])
        elif op == "TJ" and ops and isinstance(ops[-1], list):
            for x in ops[-1]:
                if isinstance(x, bytes):
                    show(x)
                elif isinstance(x, (int, float)):
                    if x < -150 and out and not out[-1].endswith((" ", "\n")):
                        out.append(" ")
                    st["x"] -= x / 1000.0 * st["size"] * st["a"]
        ops = []
        i += 1
    return "".join(out)


def _tidy(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)                    # re-join hyphenated words
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def pdf_text_python(data: bytes) -> tuple[str, int]:
    pdf = PDF(data)
    if pdf.encrypted:
        return "", 0
    pages = pdf.pages()
    parts = []
    for page, res in pages:
        try:
            parts.append(_page_text(pdf, page, res))
        except Exception:
            parts.append("")
    return _tidy("\n\n".join(parts)), len(pages)


def pdf_text(path) -> tuple[str, int, str]:
    """-> (text, n_pages, method). method: pdftotext | python | ''."""
    path = Path(path)
    data = path.read_bytes()
    if not data.startswith(b"%PDF"):
        return "", 0, ""
    n_pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", data)) or None
    exe = shutil.which("pdftotext")
    if exe:
        try:
            r = subprocess.run([exe, "-enc", "UTF-8", str(path), "-"], capture_output=True, timeout=120)
            txt = r.stdout.decode("utf-8", "ignore")
            if r.returncode == 0 and len(txt.strip()) > 200:
                return _tidy(txt), n_pages or txt.count("\x0c") or 0, "pdftotext"
        except Exception:
            pass
    txt, n = pdf_text_python(data)
    return txt, n or n_pages or 0, "python" if txt else ""


# ------------------------------------------------------------------ LaTeX

def _tex_files(raw: bytes) -> dict[str, str] | bytes:
    """e-print bytes -> {name: tex source}; returns the bytes back if it is a PDF."""
    data = raw
    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except Exception:
            return {}
    if data.startswith(b"%PDF"):
        return data
    bio = io.BytesIO(data)
    if tarfile.is_tarfile(bio):
        bio.seek(0)
        out = {}
        with tarfile.open(fileobj=bio) as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.lower().endswith((".tex", ".ltx")) and m.size < 5_000_000:
                    f = tf.extractfile(m)
                    if f:
                        out[m.name] = f.read().decode("utf-8", "ignore")
        return out
    return {"main.tex": data.decode("utf-8", "ignore")}


def _strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", s)


def _inline_inputs(src: str, files: dict[str, str], depth=0) -> str:
    if depth > 5:
        return src

    def rep(m):
        name = m.group(1).strip()
        for cand in (name, name + ".tex"):
            for k in files:
                if k == cand or k.endswith("/" + cand):
                    return _inline_inputs(_strip_comments(files[k]), files, depth + 1)
        return ""
    return re.sub(r"\\(?:input|include)\s*\{([^}]*)\}", rep, src)


def strip_latex(src: str) -> str:
    s = _strip_comments(src)
    b = s.find("\\begin{document}")
    if b >= 0:
        s = s[b + len("\\begin{document}"):]
    s = re.sub(r"\\end\{document\}.*", "", s, flags=re.S)
    s = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", s, flags=re.S)
    s = re.sub(r"\\bibliography\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:sub)*section\*?\s*(?:\[[^\]]*\])?\s*\{([^{}]*)\}", r"\n\n\1\n", s)
    s = re.sub(r"\\(?:cite[a-z]*|ref|eqref|label|includegraphics|bibliographystyle|url|pageref)\*?\s*(?:\[[^\]]*\])*\s*\{[^{}]*\}", "", s)
    s = re.sub(r"\\begin\{(?:figure|table)\*?\}(?:\[[^\]]*\])?", "\n", s)
    s = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\{[^}]*\})*(?:\[[^\]]*\])?", "\n", s)
    s = s.replace("\\&", "\x00AMP\x00").replace("\\\\", "\n").replace("&", " | ").replace("\x00AMP\x00", "&")
    s = re.sub(r"\\(?:hline|toprule|midrule|bottomrule|cline\{[^}]*\}|noindent|centering|small|footnotesize|scriptsize|normalsize|large|Large|item|maketitle|newline|par|medskip|bigskip|smallskip|vspace\*?\{[^}]*\}|hspace\*?\{[^}]*\})", " ", s)
    s = re.sub(r"\\[\'`^\"~=.]\{?([A-Za-z])\}?", r"\1", s)               # accents
    s = re.sub(r"\\%", "%", s)
    s = re.sub(r"\\\$", "$", s)
    for _ in range(3):                                                  # \cmd[opt]{arg} -> arg
        s = re.sub(r"\\[A-Za-z]+\*?\s*(?:\[[^\]]*\])?\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)
    s = re.sub(r"[{}$]", "", s)
    s = s.replace("~", " ").replace("--", "-")
    return _tidy(s)


def latex_text(raw: bytes) -> tuple[str, str]:
    """arXiv e-print -> (text, method) with method 'latex', 'python'/'pdftotext' (PDF e-print) or ''."""
    files = _tex_files(raw)
    if isinstance(files, bytes):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
            f.write(files)
            f.flush()
            t, _, m = pdf_text(f.name)
        return t, m
    if not files:
        return "", ""
    main = next((k for k, v in files.items() if "\\begin{document}" in v), None)
    src = _inline_inputs(_strip_comments(files[main]), files) if main else "\n".join(files.values())
    return strip_latex(src), "latex"
