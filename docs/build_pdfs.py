"""Build the report PDF (one file for the team; one member submits it).

Usage: python docs/build_pdfs.py [github_link]
Needs Google Chrome or Microsoft Edge (headless print-to-pdf).
"""
import subprocess
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]

link = sys.argv[1] if len(sys.argv) > 1 else "GITHUB_LINK"
browser = next(b for b in BROWSERS if Path(b).exists())
tmp = DOCS / "_report.html"
tmp.write_text((DOCS / "report.html").read_text(encoding="utf-8").replace("GITHUB_LINK", link), encoding="utf-8")
pdf = DOCS / "MussabekovP1.pdf"
subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", tmp.as_uri()], check=True, capture_output=True)
tmp.unlink()
print("wrote", pdf)
