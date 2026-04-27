#!/bin/bash

workload=${1%.*}
filename=workload/${1}

echo "======================================="
echo "Running workload: ${workload}"
echo "Architecture: ${2}"
echo "TopK: ${3}"
echo "Workspace: ${4}"
echo "======================================="

IFS=','

while read name type M K N B
do
    name=${name#*/}
    B=${B%?}

    echo "[RUNNING] ${name}  (M=${M}, K=${K}, N=${N}, B=${B})"

    mkdir -p ./${4}/${workload}_${2}/progress

    nohup python -OO compile.py \
        -A ${2} \
        -W ${type} \
        -N ${name} \
        -S ${M} ${K} ${N} ${B} \
        -O ${workload}_${2} \
        -WS ${4} \
        -Q \
        -K 50 \
        -UU \
        > ./${4}/${workload}_${2}/progress/${name}.log 2>&1 &

done < $filename

echo "======================================="
echo "All jobs launched in background"
echo "Check logs in: ${4}/${workload}_${2}/progress/"
echo "======================================="