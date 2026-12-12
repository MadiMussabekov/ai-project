"""Build one report PDF per member (name on top, as the exam rules require).

Usage: python docs/build_pdfs.py [github_link]
Needs Google Chrome or Microsoft Edge (headless print-to-pdf).
"""
import subprocess
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "pdf"
OUT.mkdir(exist_ok=True)
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
MEMBERS = [
    ("Mussabekov", "Madi Mussabekov", "team lead; bandit agents, Q-learning, features, integration"),
    ("Amen", "Azat Amen", "datasets, domain corpus, question generation"),
    ("Kabdrakhmanov", "Altair Kabdrakhmanov", "retrieval backends, answer generation"),
    ("Abutalifov", "Azat Abutalifov", "evaluation harness, oracle table, statistics"),
    ("Assylbekov", "Aslanbek Assylbekov", "rule-based, classifier and reward-regression routers"),
    ("Utzhanov", "Shyngys Utzhanov", "LLM router, Streamlit demo, reliability check"),
]

link = sys.argv[1] if len(sys.argv) > 1 else "GITHUB_LINK"
browser = next(b for b in BROWSERS if Path(b).exists())
html = (DOCS / "report.html").read_text(encoding="utf-8").replace("GITHUB_LINK", link)
for last, full, role in MEMBERS:
    page = html.replace('<div class="who" id="member">Team report</div>',
                        f'<div class="who" id="member"><b>{full}</b> &middot; {role}</div>')
    tmp = DOCS / f"_{last}.html"
    tmp.write_text(page, encoding="utf-8")
    pdf = OUT / f"{last}P1.pdf"
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", tmp.as_uri()], check=True, capture_output=True)
    tmp.unlink()
    print("wrote", pdf)
