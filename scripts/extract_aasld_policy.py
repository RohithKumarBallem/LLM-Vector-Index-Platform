"""Derive access-policy labels from AASLD chunk metadata (run once; output is committed).

tenant = which guideline the chunk comes from (document order mod 10)
level  = section heading depth: h2 -> 0, h3 -> 1, h4 and deeper -> 2 (deeper sections need more clearance)
"""
import json
import sys

import numpy as np

chunks = json.load(open(sys.argv[1]))
docs = {fid: i for i, fid in enumerate(sorted({c["metadata"]["file_id"] for c in chunks}))}
tenant = np.array([docs[c["metadata"]["file_id"]] % 10 for c in chunks], dtype=np.int8)
level = np.array([min(2, max(0, int(c["metadata"].get("level", 2)) - 2)) for c in chunks], dtype=np.int8)
np.savez_compressed(sys.argv[2], tenant=tenant, level=level)
print(len(chunks), "chunks;", len(docs), "guidelines; level counts", np.bincount(level).tolist())
