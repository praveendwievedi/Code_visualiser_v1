"""The data/ folder: Markdown files that are the only store.

Each .md is readable text followed by a JSON block that the app reads back. The block is
rewritten from scratch on every save, so hand edits above it are not kept.
"""
import hashlib, json, os, re, tempfile, threading
from pathlib import Path

OPEN, CLOSE = "<!-- cfv-data\n", "\n-->"
TOP = "<top level>"
RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.I)
UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f\ud800-\udfff]')

def digest(text):
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()

def safe_part(part):
    """One client-supplied name as a file name. Raises ValueError for traversal."""
    if not isinstance(part, str) or part in ("", ".", "..") or "\0" in part:
        raise ValueError("invalid path")
    clean = UNSAFE.sub("_", part).rstrip(". ")
    if RESERVED.match(clean):
        clean = "_" + clean
    if clean != part or len(clean) > 60:  # keep altered names distinct
        clean = f"{clean[:50]}~{digest(part)[:8]}"
    return clean

class Store:
    def __init__(self, data_dir):
        self.data = Path(data_dir)
        self.lock = threading.RLock()  # guards every read-modify-write

    # paths
    def inside(self, *parts):
        path = self.data.joinpath(*parts)
        if not path.resolve().is_relative_to(self.data.resolve()):  # symlinks
            raise ValueError("invalid path")
        return path

    def file_dir(self, root, path):
        """The folder for one source file. root is None for a single-file upload."""
        if not isinstance(path, str):
            raise ValueError("invalid path")
        parts = [safe_part(p) for p in path.split("/")]
        if root is None:
            if len(parts) != 1:
                raise ValueError("a single file cannot be in a folder")
            return self.inside(*parts)
        root = safe_part(root)
        if parts[0].lower() == f"{root}_overview.md".lower():
            parts[0] += "~dir"
        return self.inside(root, *parts)

    def root_file(self, root):
        root = safe_part(root)
        return self.inside(root, f"{root}_overview.md")

    # one file
    def read(self, path):
        try:
            text = path.read_text(encoding="utf-8")
            start = text.rindex(OPEN) + len(OPEN)
            data = json.loads(text[start:text.index(CLOSE, start)])
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def write(self, path, body, data):
        """Atomic write. An unreadable existing file is kept as .bak, never overwritten."""
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and self.read(path) is None:
            n = 1
            while (backup := path.with_name(f"{path.name}.{n}.bak")).exists():
                n += 1
            os.replace(path, backup)
        # Escaping < and > means the content can never close or fake the block.
        block = json.dumps(data, indent=1).replace("<", "\\u003c").replace(">", "\\u003e")
        handle, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with open(handle, "w", encoding="utf-8", errors="replace") as out:
                out.write(f"{body}\n{OPEN}{block}{CLOSE}\n")
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)

    def repair(self, folder):
        """Bring back the Q&A of damaged files. Returns warnings for those where none was found.
        The damaged original is kept as .bak, now or when the file is next written."""
        warnings = []
        for path in sorted(folder.glob("*.md")):
            if self.read(path) is not None:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                entries = recover_qa(text)
                if entries:
                    data = {"qa": entries}
                    if path.name == "overview.md":
                        self.save_overview(folder, data)
                    else:
                        data["name"] = entries[0]["function"] or path.stem
                        self.write(path, render_function("", data, []), data)
                    continue
            except OSError:
                pass
            warnings.append(("damaged_file", f"{folder.name}/{path.name} is damaged and no notes could be "
                                             "recovered from it. It is not deleted: it stays, or is kept as .bak."))
        return warnings

    # folder overview
    def save_root(self, root, data):
        body = [f"# {root}", "", data.get("overview", ""), "", "## Files", ""]
        body += [f"- `{path}`: {brief}" for path, brief in data.get("files", {}).items()]
        self.write(self.root_file(root), "\n".join(body), data)

    # a file's overview.md
    def overview(self, folder):
        return self.read(folder / "overview.md") or {}

    def save_overview(self, folder, data):
        self.write(folder / "overview.md", render_overview(data), data)

    # analysis
    def functions(self, folder):
        """{file name: data} for the readable function files in a folder."""
        found = {p.name: self.read(p) for p in folder.glob("*.md") if p.name != "overview.md"}
        return {name: data for name, data in found.items() if data and "name" in data}

    def save_analysis(self, folder, path, sha, analysis):
        """Function files first, overview.md (which marks the file as cached) last."""
        overview = self.overview(folder)
        overview.pop("hash", None)
        overview["path"] = path
        self.save_overview(folder, overview)

        old = self.functions(folder)
        names = {data["name"]: file for file, data in old.items()}  # Q&A follows the name
        taken = {file.lower() for file in old} | {"overview.md"}
        refs, used = [], set()
        for entry in analysis["functions"]:
            name = entry["name"]
            if name == TOP:
                refs.append({"entry": entry})
                continue
            file = names.get(name)
            if not file:
                stem = UNSAFE.sub("_", name)[:60].strip(". ") or "function"
                if RESERVED.match(stem):
                    stem = "_" + stem
                file, n = f"{stem}.md", 1
                while file.lower() in taken:
                    n += 1
                    file = f"{stem}_{n}.md"
            taken.add(file.lower())
            used.add(file)
            data = {"name": name, "hash": sha, "entry": entry, "qa": old.get(file, {}).get("qa", [])}
            called_by = [f["name"] for f in analysis["functions"] if calls(f, name)]
            self.write(folder / file, render_function(path, data, called_by), data)
            refs.append({"file": file})

        for file, data in old.items():  # functions that are gone
            if file in used:
                continue
            if data.get("qa"):
                data["stale"] = True
                self.write(folder / file, render_function(path, data, []), data)
            else:
                (folder / file).unlink()

        overview.update(hash=sha, functions=refs,
                        analysis={k: v for k, v in analysis.items() if k != "functions"})
        self.save_overview(folder, overview)

    def load_analysis(self, folder, sha):
        """The saved analysis if it is complete and matches this content, else None."""
        overview = self.overview(folder)
        if overview.get("hash") != sha or "analysis" not in overview:
            return None
        functions = []
        for ref in overview.get("functions", []):
            if "entry" in ref:
                functions.append(ref["entry"])
                continue
            data = self.read(folder / ref["file"])
            if not data or data.get("hash") != sha:
                return None
            functions.append(data.get("entry"))
        return {**overview["analysis"], "functions": functions}

    def save_trace(self, folder, trace):
        """A new walkthrough; everything else in the saved analysis stays."""
        overview = self.overview(folder)
        overview["analysis"].update(trace)
        self.save_overview(folder, overview)

    # questions and answers
    def qa(self, folder):
        entries = list(self.overview(folder).get("qa", []))
        for data in self.functions(folder).values():
            entries += data.get("qa", [])
        return sorted(entries, key=lambda e: e.get("time", ""))

    def target(self, folder, function):
        """(file name or None for overview.md, its data) that holds Q&A about function."""
        for file, data in self.functions(folder).items():
            if data["name"] == function:
                return file, data
        return None, self.overview(folder)

    def add_qa(self, folder, path, entry):
        with self.lock:
            file, data = self.target(folder, entry["function"])
            data.setdefault("qa", []).append(entry)
            if file:
                called_by = [d["name"] for d in self.functions(folder).values() if calls(d.get("entry", {}), data["name"])
                             and not d.get("stale")]
                self.write(folder / file, render_function(path, data, called_by), data)
            else:
                data.setdefault("path", path)
                self.save_overview(folder, data)

def calls(entry, name):
    return bool({name, name.split(".")[-1]} & set(map(str, entry.get("calls") or [])))

def render_qa(entries):
    if not entries:
        return []
    out = ["", "## Notes / Q&A"]
    for e in entries:
        where = f"lines {e['from']}-{e['to']}" + (f", {e['function']}" if e["function"] else "")
        out += ["", f"### {e['time']} ({where})", "", f"**Q:** {e['question']}", "", f"**A:** {e['answer']}"]
    return out

def recover_qa(text):
    """Q&A from a damaged file: from its data block if that part is intact, else from the text."""
    found = []
    start = text.rfind('"qa": ')
    if start >= 0:
        try:
            found = json.JSONDecoder().raw_decode(text, start + 6)[0]
        except ValueError:
            pass
    keys = ("time", "from", "to", "function", "question", "answer")
    if not (isinstance(found, list) and found and all(isinstance(e, dict) and set(keys) <= set(e) for e in found)):
        notes = text.partition("\n## Notes / Q&A\n")[2].rsplit("\n<!-- cfv-data", 1)[0].rstrip()
        head = r"### (\S+ \S+) \(lines (\d+)-(\d+)(?:, ([^\n]*))?\)\n"
        parts = re.split("^" + head, notes, flags=re.M)
        found = []
        for time, first, last, function, body in zip(*(parts[i::5] for i in range(1, 6))):
            question, mark, answer = body.strip().partition("\n\n**A:** ")
            if mark and question.startswith("**Q:** "):
                found.append({"time": time, "from": int(first), "to": int(last), "function": function,
                              "question": question[7:], "answer": answer})
    return found

def render_function(path, data, called_by):
    f = data.get("entry", {})
    out = [f"# {data['name']}", "", f"File: `{path}`, line {f.get('line', '?')}"]
    if data.get("stale"):
        out += ["", "_No longer in the file; kept for its notes._"]
    for title, key in (("Purpose", "does"), ("Inputs", "inputs"), ("Outputs", "outputs")):
        out += ["", f"## {title}", "", str(f.get(key, ""))]
    out += ["", "## Step-by-step logic", ""]
    out += [f"{n}. {step}" for n, step in enumerate(f.get("logic") or [], 1)]
    out += ["", "## Calls", "", ", ".join(map(str, f.get("calls") or [])) or "none",
            "", "## Called by (in this file)", "", ", ".join(called_by) or "none"]
    return "\n".join(out + render_qa(data.get("qa")))

def render_overview(data):
    out = [f"# {data.get('path', '')}", "", data.get("brief", "")]
    if data.get("overview") and data.get("overview") != data.get("brief"):
        out += ["", data["overview"]]
    a = data.get("analysis")
    if a:
        out += ["", "## Program flow", "", str(a.get("summary", "")), "", f"Scenario: {a.get('scenario', '')}", ""]
        out += [f"{n}. line {s.get('line', '?')} ({s.get('function', '')}): {s.get('what', '')}"
                for n, s in enumerate(a.get("steps", []), 1)]
        out += ["", "## Where things change", ""]
        for item in a.get("state", []):
            out.append(f"- {item.get('name', '')} ({item.get('kind', '')})")
            out += [f"  - line {c.get('line', '?')}: {c.get('how', '')}" for c in item.get("changes") or []]
        out += ["", "## Line notes"]
        for note in a.get("lines", []):
            out += ["", f"### Lines {note.get('from', '?')}-{note.get('to', '?')}"]
            out += [f"- {key.title()}: {note.get(key, '')}"
                    for key in ("what", "why", "without", "before", "after")]
    return "\n".join(out + render_qa(data.get("qa")))
