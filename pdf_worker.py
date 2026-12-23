"""Standalone PDF parser. Only framed stdin and stdout cross the worker boundary."""

import base64
import codecs
from contextlib import redirect_stdout
import ctypes
import json
import math
from pathlib import Path
import re
import resource
import sys

# Isolated Python omits the script directory. Resolve this trusted sibling before confinement.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunking import chunk_text

MAX_PAGES = 20
MAX_ITEMS = 160
MAX_OUTPUT = 6_000_000
SKILLS_HEADING = re.compile(
    r"(?i)^(?:(?:technical|core|professional|relevant|key) +)?(?:skills|competencies|tech +stack)(?:\s*(?:&|and)\s*\w+)?\s*:?$"
)
INLINE_SKILLS_HEADING = re.compile(
    r"(?i)^(?:(?:technical|core|professional|relevant|key) +)?(?:skills|competencies|tech +stack)(?:\s*(?:&|and)\s*\w+)?\s*:\s*(.+)$"
)
SECTION_HEADING = re.compile(
    r"(?i)^(?:(?:work|professional|relevant) +)?(?:experience|education|projects|certifications|"
    r"summary|profile|objective|awards?(?:\s*&\s*activities)?|activities|interests|languages|publications)\s*:?$"
)
CHART_CAPTION = re.compile(r"(?i)^(figure|fig\.|chart|graph)\s+\w+")


def confine():
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (1536 * 1024**2,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (20, 22))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT,) * 2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform == "darwin":
        sandbox = ctypes.CDLL("/usr/lib/libsandbox.1.dylib")
        sandbox.sandbox_init.argtypes = (ctypes.c_char_p, ctypes.c_uint64, ctypes.c_void_p)
        profile = b"(version 1) (deny default) (allow sysctl-read)"
        if sandbox.sandbox_init(profile, 0, None):
            raise RuntimeError("Sandbox unavailable")
    elif sys.platform == "linux":
        linux_filter()
    else:
        raise RuntimeError("Sandbox unavailable")


def linux_filter():
    # Deny every syscall not needed for in-memory parsing of an inherited pipe.
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = (ctypes.c_uint32,)
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    lib.seccomp_rule_add.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint)
    lib.seccomp_load.argtypes = (ctypes.c_void_p,)
    lib.seccomp_release.argtypes = (ctypes.c_void_p,)
    context = lib.seccomp_init(0x00050001)  # Return EPERM for unlisted syscalls.
    if not context:
        raise RuntimeError("Sandbox unavailable")
    try:
        allowed = (
            "read write readv writev close fstat newfstatat statx lseek fcntl "
            "mmap munmap mremap mprotect brk madvise futex futex_time64 "
            "clock_gettime clock_gettime64 getpid gettid getuid geteuid getrandom "
            "prlimit64 rseq rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack exit exit_group"
        ).split()
        for name in allowed:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and lib.seccomp_rule_add(context, 0x7FFF0000, number, 0):
                raise RuntimeError("Sandbox unavailable")
        if lib.seccomp_load(context):
            raise RuntimeError("Sandbox unavailable")
    finally:
        lib.seccomp_release(context)


def passages(lines):
    for line in lines:
        yield from chunk_text(line)


def page_text(blocks, initial_section=None):
    """Keep section labels with their content, including separately positioned body blocks."""
    section = initial_section
    body = []
    for block in blocks:
        if block[6] != 0:
            continue
        if CHART_CAPTION.match(block[4].strip()):
            for chunk in passages([" ".join(body)]):
                yield section, "Text", chunk
            body.clear()
            for chunk in passages([block[4]]):
                yield section, "Chart", chunk
            continue
        for raw in block[4].splitlines():
            line = raw.strip()
            if not line:
                continue
            if inline_skills := INLINE_SKILLS_HEADING.fullmatch(line):
                for chunk in passages([" ".join(body)]):
                    yield section, "Text", chunk
                body.clear()
                section = "Skills"
                body.append(inline_skills.group(1))
            elif SKILLS_HEADING.fullmatch(line) or SECTION_HEADING.fullmatch(line):
                for chunk in passages([" ".join(body)]):
                    yield section, "Text", chunk
                body.clear()
                section = "Skills" if SKILLS_HEADING.fullmatch(line) else line.rstrip(":")
            else:
                body.append(line)
        if section == "Skills":
            for chunk in passages([" ".join(body)]):
                yield section, "Text", chunk
            body.clear()
    for chunk in passages([" ".join(body)]):
        yield section, "Text", chunk


def first_page_title(page):
    """Select prominent heading text near the top of the first page."""
    candidates = []
    area = page.rect
    for block in page.get_text("dict", flags=3, sort=True)["blocks"]:
        for line in block.get("lines", []):
            if line["dir"][0] < 0.95 or line["bbox"][1] > area.y0 + area.height * 0.30:
                continue
            spans = [span for span in line["spans"] if span["text"].strip()]
            if not spans:
                continue
            text = " ".join("".join(span["text"] for span in spans).split())
            size = max(span["size"] for span in spans)
            if 4 <= len(text) <= 220 and size >= 14 and any(char.isalpha() for char in text):
                candidates.append((size, line["bbox"], text))
    if not candidates:
        return None
    size, box, title = max(candidates, key=lambda item: (item[0], -item[1][1]))
    lines = [
        (bounds[1], text) for line_size, bounds, text in candidates
        if abs(line_size - size) < 0.5 and abs(bounds[1] - box[1]) <= 1.5 * size
    ]
    return " ".join(text for _, text in sorted(lines))[:220]


def parse(pymupdf, raw):
    items = []
    previews = []
    section = None
    with pymupdf.open(stream=raw, filetype="pdf") as pdf:
        if not pdf.is_pdf or pdf.needs_pass or not 1 <= len(pdf) <= MAX_PAGES:
            return {"error": "Use an unlocked PDF with 1–20 pages."}
        for number, page in enumerate(pdf, 1):
            if number == 1 and (title := first_page_title(page)):
                items.append({"page": 1, "kind": "Text", "text": title, "section": "Document title"})
            words = page.get_text("blocks", sort=True)
            for section, kind, chunk in page_text(words, section):
                items.append({"page": number, "kind": kind, "text": chunk, "section": section})
            for table in page.find_tables().tables[:4]:
                headers = table.header.names if table.header else []
                for row in table.extract()[:25]:
                    fields = [
                        f"{header}: {value}" if header and header != value else str(value)
                        for header, value in zip(headers, row) if value and str(value).strip()
                    ]
                    for chunk in passages([" | ".join(fields)]):
                        items.append({"page": number, "kind": "Table", "text": chunk})
            if len(items) > MAX_ITEMS or sum(len(item["text"]) for item in items) > 100_000:
                return {"error": "This PDF contains too much text to index in the demo."}
            longest = max(page.rect.width, page.rect.height)
            if not math.isfinite(longest) or longest <= 0:
                return {"error": "This PDF contains an invalid page size."}
            scale = min(1.5, 650 / longest)
            image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False, annots=False)
            previews.append(base64.b64encode(image.tobytes("png")).decode("ascii"))
            if sum(map(len, previews)) > 5_000_000:
                return {"error": "This PDF's page previews exceed the demo limit."}
    if not items:
        return {"error": "This PDF has no extractable text. Scanned documents need OCR."}
    return {"evidence": items, "previews": previews}


def main():
    # Import trusted dependencies and warm lazy parser helpers before restricting syscalls.
    import pymupdf
    from pymupdf import table  # noqa: F401
    pymupdf.TOOLS.mupdf_display_errors(False)
    codecs.lookup("raw_unicode_escape")
    with pymupdf.open() as warmup:
        page = warmup.new_page()
        page.insert_text((40, 40), "Warm up")
        page.get_text("blocks")
        page.find_tables()
        page.get_pixmap().tobytes("png")
    try:
        confine()
    except (OSError, RuntimeError, ValueError):
        print('{"error":"Personal PDF uploads are unavailable because worker isolation could not start."}')
        return
    raw = sys.stdin.buffer.read(5_000_001)
    if len(raw) > 5_000_000 or not raw.startswith(b"%PDF-"):
        print('{"error":"Upload a valid PDF up to 5 MB."}')
        return
    try:
        # Table extraction may emit diagnostics. Keep stdout reserved for the result.
        with redirect_stdout(sys.stderr):
            result = parse(pymupdf, raw)
    except (RuntimeError, ValueError, OverflowError, TypeError, IndexError, AttributeError, MemoryError):
        result = {"error": "This PDF could not be processed within the worker limits."}
    print(json.dumps(result, ensure_ascii=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
