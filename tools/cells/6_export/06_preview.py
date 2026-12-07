# ---- preview of results/REPORT.md (aggregate only) ----
import zipfile, re
from IPython.display import Markdown, display
with zipfile.ZipFile(RES["public_zip"]) as z: display(Markdown(re.sub(r"!\[.*?\]\(figures/.*?\)", "", z.read("results/REPORT.md").decode())))
