"""Download the three public datasets into ./data (or $P2G_DATA), exactly as used for the README results.
  GAPS (xavriley/GAPS): classical guitar MusicXML tabs + metadata/splits        -> data/GAPS
  POP909-CL (Itsuki-music/POP909-CL-Dataset): processed piano MIDI + chord CSVs -> data/POP909-CL
  Fretwork (HooshangBakht/fretwork-guitar-dataset): chord shapes for R_idiom/B2 -> data/fretwork
Then run: python scripts/build_data.py"""
import os
import sys
import zipfile

from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, ".")
from p2g.splits import DATA  # noqa: E402

os.makedirs(DATA, exist_ok=True)
os.chdir(DATA)
snapshot_download("xavriley/GAPS", repo_type="dataset", local_dir="GAPS",
                  allow_patterns=["musicxml/**", "midi/**", "*.csv", "README.md", "syncpoints/**"])
snapshot_download("Itsuki-music/POP909-CL-Dataset", repo_type="dataset", local_dir="POP909-CL",
                  ignore_patterns=["*.zip"])
for f in ["POP909_processed.zip", "README.md", "process_pop909.py"]:
    hf_hub_download("Itsuki-music/POP909-CL-Dataset", f, repo_type="dataset", local_dir="POP909-CL")
with zipfile.ZipFile("POP909-CL/POP909_processed.zip") as z:
    z.extractall("POP909-CL/zip_extract")
for f in ["chords.json", "README.md", "index.json"]:
    hf_hub_download("HooshangBakht/fretwork-guitar-dataset", f, repo_type="dataset", local_dir="fretwork")
print("data ready in", os.path.abspath(DATA))
