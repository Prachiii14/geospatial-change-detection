"""
apply_gemini_patch.py - switch building_change.py from "one Gemini request per candidate" to the quota-friendly batched review
in gemini_review.py. Run it once, in the folder that holds building_change.py:

    python apply_gemini_patch.py            (patches ./building_change.py, keeps a backup building_change.py.bak)
    python apply_gemini_patch.py path\\to\\building_change.py
"""
import re
import sys
import shutil

path = sys.argv[1] if len(sys.argv) > 1 else "building_change.py"
src = open(path, encoding="utf-8").read()

if "review_candidates" in src:
    print("Already patched - nothing to do.")
    sys.exit(0)

pattern = re.compile(r'    reviews = \{\}\n    if gemini_stats\["enabled"\] and cands:\n.*?(?=\n    for cd in cands:\n)', re.S)
if not pattern.search(src):
    print("Could not find the Gemini review block in", path, "- your file differs from the one this patch expects.")
    sys.exit(1)

new_block = '''    reviews = {}
    if gemini_stats["enabled"] and cands:
        # one request reviews many candidates (see gemini_review.py): stays inside the free Gemini quota
        try:
            from .gemini_review import review_candidates
        except ImportError:
            from gemini_review import review_candidates
        reviews = review_candidates(cands[:gemini_max_candidates], bef, aft, gemini_stats["model"], gemini_stats)
'''
shutil.copyfile(path, path + ".bak")
open(path, "w", encoding="utf-8").write(pattern.sub(lambda m: new_block.rstrip("\n"), src, count=1))
print("Patched", path, "(backup:", path + ".bak)")
print("Next: put gemini_review.py in the same folder and restart the app.")