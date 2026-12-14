"""Reduced batch development runner for constrained Linux hosts."""
from pathlib import Path
import sys
from multi12 import OPTIONS,probe
OPTIONS.update(num_batch=32,use_mmap=True)
if __name__=='__main__':
    probe(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
