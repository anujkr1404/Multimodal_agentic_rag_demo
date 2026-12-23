"""Launch a fresh resource-limited process for each untrusted PDF."""

import base64
import binascii
import json
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Event, Thread

import psutil

from chunking import CHUNK_SIZE

WORKER = Path(__file__).with_name("pdf_worker.py").resolve()
MEMORY_LIMIT = 512 * 1024**2
WALL_TIMEOUT_SECONDS = 25


def watch_memory(process, stop, exceeded):
    try:
        worker = psutil.Process(process.pid)
        while not stop.is_set():
            if worker.memory_info().rss > MEMORY_LIMIT:
                exceeded.set()
                process.kill()
                return
            stop.wait(0.025)
    except (psutil.NoSuchProcess, ProcessLookupError):
        return


def parse_pdf(data):
    if not data.startswith(b"%PDF-"):
        raise ValueError("Upload a valid PDF.")
    # A private anonymous output file lets RLIMIT_FSIZE bound worker output.
    with TemporaryFile() as output:
        try:
            with subprocess.Popen(
                [sys.executable, "-I", "-B", str(WORKER)],
                stdin=subprocess.PIPE, stdout=output, stderr=subprocess.DEVNULL,
                cwd="/", env={"LANG": "C.UTF-8", "PATH": "/usr/bin:/bin"},
            ) as process:
                stop, exceeded = Event(), Event()
                monitor = Thread(target=watch_memory, args=(process, stop, exceeded))
                monitor.start()
                try:
                    process.communicate(input=data, timeout=WALL_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                    raise
                finally:
                    stop.set()
                    monitor.join()
                if exceeded.is_set():
                    raise ValueError("This PDF exceeded the worker memory limit. Try a smaller document.")
                returncode = process.returncode
            if returncode:
                if returncode == -getattr(signal, "SIGXCPU", 24):
                    raise ValueError("This PDF exceeded the worker CPU limit. Try a smaller document.")
                raise ValueError("The PDF worker stopped before it could finish.")
            output.seek(0)
            payload = json.loads(output.read(6_000_001))
        except subprocess.TimeoutExpired:
            raise ValueError("This PDF took too long to process. Try a smaller document.") from None
        except (OSError, json.JSONDecodeError):
            raise ValueError("The PDF worker could not read this document.") from None
    if not isinstance(payload, dict):
        raise ValueError("The PDF worker returned an invalid result.")
    if "error" in payload and isinstance(payload["error"], str):
        raise ValueError(payload["error"])
    previews, evidence = payload.get("previews"), payload.get("evidence")
    if (not isinstance(previews, list) or not 1 <= len(previews) <= 20
            or not isinstance(evidence, list) or not 1 <= len(evidence) <= 160):
        raise ValueError("The PDF worker returned an invalid result.")
    try:
        for preview in previews:
            if not isinstance(preview, str) or not base64.b64decode(preview, validate=True).startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError
        for item in evidence:
            if (not isinstance(item, dict) or not {"page", "kind", "text"} <= item.keys()
                    or item.keys() - {"page", "kind", "text", "section"}
                    or type(item["page"]) is not int or not 1 <= item["page"] <= len(previews)
                    or item["kind"] not in ("Text", "Table", "Chart")
                    or not isinstance(item["text"], str) or not 1 <= len(item["text"]) <= CHUNK_SIZE
                    or (item.get("section") is not None and (
                        not isinstance(item["section"], str) or len(item["section"]) > 100
                    ))):
                raise ValueError
    except (ValueError, binascii.Error):
        raise ValueError("The PDF worker returned an invalid result.") from None
    return payload
