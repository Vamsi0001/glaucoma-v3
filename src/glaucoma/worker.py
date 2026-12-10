"""python -m glaucoma.worker JOBS.json PHASE1_ROOT EXP_ROOT HOURS NAME"""
import sys
from .experiments import worker_main

if __name__ == "__main__":
    worker_main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5])
