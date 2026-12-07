#!/usr/bin/env bash
# asp floorplan solve on a hand-written task graph and the U280 platform model the package
# ships: four tasks too large for one SLR (a 512-bit chain load -> comp -> comp -> store,
# the two ends on HBM ports), no Vivado, a few seconds. Needs AutoBridge's environment
# (the site config's autobridge_python, docs/site-setup.md).
#
#   docs/examples/floorplan/run.sh [OUT]      (OUT defaults to /tmp/asp-floorplan-example)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
plat="$here/../../../agentsparse/flow/data/fit_u280_region.json"
out=${1:-/tmp/asp-floorplan-example}
echo "\$ asp floorplan solve --platform agentsparse/flow/data/fit_u280_region.json --graph graph.json --connectivity link.ini --out OUT"
asp floorplan solve --platform "$plat" --graph "$here/graph.json" \
    --connectivity "$here/link.ini" --out "$out"
