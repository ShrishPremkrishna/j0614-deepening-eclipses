#!/bin/bash
# Rebuild every number, table, figure and the PDF from data/.
#   ./run.sh          everything (about 8 minutes on 8 cores)
#   ./run.sh paper    only the last steps: numbers, figures, PDF
#   ./run.sh deep     first redo the test on artificial stars and the model curves; needs PYE = a Python with ellc 1.9.1
# A rebuild gives the same results/numbers.json; compare it with the shipped one (git diff). SOURCE_DATE_EPOCH fixes the date in the PDF.
# PY = Python with the packages in requirements.txt (default python3). TECTONIC = path to tectonic (default: on the PATH).
set -e; cd "$(dirname "$0")/src"; PY=${PY:-python3}; T=${TECTONIC:-tectonic}; L=../results/logs; mkdir -p $L; export SOURCE_DATE_EPOCH=1797958800 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run(){ echo "== $1"; "$PY" $1.py > $L/$1.log 2>&1 || { echo "FAILED: $1"; tail -5 $L/$1.log; exit 1; }; }
if [ "$1" = deep ]; then
  F=$(mktemp -d)/stars.npz; "$PYE" known_answers.py make "$F"; "$PY" known_answers.py fit "$F" > $L/known_answers.log; "$PY" freeze_geometry.py phoebe; "$PYE" freeze_geometry.py ellc; "$PY" freeze_curves.py
fi
if [ "$1" != paper ]; then for s in timing plates_eu depth shape alias physics extras predict check_fresh; do run $s; done; fi
run texnumbers; run figs; cd ..; "$T" -X compile main.tex > results/logs/latex.log 2>&1 || { grep -i error results/logs/latex.log; exit 1; }
if grep -iE "undefined (citation|reference)|citation .* undefined" results/logs/latex.log; then exit 1; fi
ls -la main.pdf
