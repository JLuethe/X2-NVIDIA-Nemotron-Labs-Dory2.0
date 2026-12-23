#!/usr/bin/env bash
source "$(dirname "$0")/v06-common.sh"
if (($#==0)); then set -- 4 1 2 3; fi
for k; do
    [[ $k =~ ^[1-4]$ ]] || exit 2
    order=(hmx mv)
    if ((k%2)); then order=(mv hmx); fi
    for mode in "${order[@]}"; do run "$mode" "$mode" "$k" --quick; done
done
