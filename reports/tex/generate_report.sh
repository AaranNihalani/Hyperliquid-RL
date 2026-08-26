#!/usr/bin/env bash
# Compiles report(s) from reports/tex/*.tex via tectonic, copies the resulting PDF up into
# reports/, and cleans up auxiliary files (.aux/.log/.out/etc.) afterward.
#
# Usage:
#   ./generate_report.sh                          # compile every .tex file in this directory
#   ./generate_report.sh 00_market-maker-identification   # compile just this one (no .tex needed)
#
# Uses tectonic (installed in the hyperliquid-rl conda env), which fetches missing LaTeX
# packages on demand and runs all passes it needs (including cross-reference reruns) in one
# invocation -- no system TeX install, no manual multi-pass, no font-cache setup required.

set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORTS_DIR="$(dirname "$SCRIPT_DIR")"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate hyperliquid-rl

cd "$SCRIPT_DIR"

if [ "$#" -ge 1 ]; then
    targets=("$@")
else
    targets=()
    for f in *.tex; do
        targets+=("${f%.tex}")
    done
fi

overall_status=0

for name in "${targets[@]}"; do
    name="${name%.tex}"
    tex_file="${name}.tex"
    if [ ! -f "$tex_file" ]; then
        echo "SKIP: $tex_file not found"
        overall_status=1
        continue
    fi

    echo "=== Compiling $name ==="
    if tectonic "$tex_file" > "/tmp/${name}_tectonic.log" 2>&1 && [ -f "${name}.pdf" ]; then
        mv "${name}.pdf" "${REPORTS_DIR}/${name}.pdf"
        rm -f "${name}.aux" "${name}.log" "${name}.out" "${name}.toc" \
              "${name}.fls" "${name}.fdb_latexmk" "${name}.synctex.gz"
        rm -f "/tmp/${name}_tectonic.log"
        echo "OK: ${REPORTS_DIR}/${name}.pdf"
    else
        echo "FAILED: $name -- see /tmp/${name}_tectonic.log"
        tail -30 "/tmp/${name}_tectonic.log"
        overall_status=1
    fi
done

exit $overall_status
