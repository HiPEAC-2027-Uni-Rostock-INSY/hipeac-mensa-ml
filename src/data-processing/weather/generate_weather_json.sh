#!/usr/bin/env bash

exec="./weather.py"
goal="../../../data/canonical/weather.json"

help="script for weather data conversion. usage: [-h] [-k],   h: show this help, k: keep otherwise temporary output.json"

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
		echo "$help"
		exit 1
		;;
	esac
done
shift "$(($OPTIND - 1))"

echo "running $exec"
python3 $exec

echo "formatting and writing into $goal"
python3 -m json.tool output.json >$goal

if [ "$removeout" = true ]; then
	echo "deleting output.json"
	rm output.json
else
	echo "keeping output.json"
fi

echo "All done :)"
