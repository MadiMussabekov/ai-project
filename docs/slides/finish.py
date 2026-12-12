"""Post-process: drop folder entries from the pptx zip, export PDF via PowerPoint, rasterize for QA."""
import sys, zipfile, shutil, subprocess
from pathlib import Path
deck = Path(__file__).resolve().parents[1] / "Defense_Adaptive_Retrieval_Routing.pptx"
tmp = deck.with_suffix(".tmp")
with zipfile.ZipFile(deck) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        if not it.filename.endswith("/"):
            zo.writestr(it, zi.read(it.filename))
shutil.move(tmp, deck)
if "--render" in sys.argv:
    pdf = deck.with_suffix(".pdf")
    ps = (f"$pp=New-Object -ComObject PowerPoint.Application; $p=$pp.Presentations.Open('{deck}',$true,$false,$false);"
          f"$p.SaveAs('{pdf}',32); $p.Close(); $pp.Quit()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    import pypdfium2 as p
    out = Path(sys.argv[sys.argv.index("--render") + 1])
    d = p.PdfDocument(str(pdf))
    for i in range(len(d)):
        d[i].render(scale=1.6).to_pil().save(out / f"slide-{i+1:02d}.png")
    print(len(d), "slides rendered")
