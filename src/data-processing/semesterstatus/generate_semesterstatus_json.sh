#!/usr/bin/env bash

# Iteration-4 canonicalization driver: academic calendar + MV holidays.
# Runs the stdlib-only generator (schema v1), validates loudly, and formats
# the canonical JSON into data/canonical/semesterstatus.json.
#
# For a scratch/other working tree use the generator directly, e.g.
#   python3 semesterstatus_json.py

exec="./semesterstatus_json.py"
goal="../../../data/canonical/semesterstatus.json"

help="script for semesterstatus data conversion. usage: [-h] [-k],   h: show this help, k: keep otherwise temporary output.json"

# resolve everything relative to this script's location,
# so it can be run from anywhere in the repo
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

removeout=true
while getopts 'hk' OPTION; do
	case "$OPTION" in
	h)
		echo "$help"
		exit 0
		;;
	k)
		removeout=false
		;;
	\?)
		echo "Unknown option: -$OPTARG" >&2
		echo "$help" >&2
		exit 1
		;;
	esac
done
shift "$(($OPTIND - 1))"

echo "running $exec"
python3 $exec || exit 1

echo "formatting and writing into $goal"
python3 -m json.tool output.json >$goal || exit 1

if [ "$removeout" = true ]; then
	echo "deleting output.json"
	rm output.json
else
	echo "keeping output.json"
fi

echo "All done :)"
