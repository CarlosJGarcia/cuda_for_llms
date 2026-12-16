#!/usr/bin/env bash

# Treat any reference to an unset (uninitialized) variable as an error, print a message and exit
set -u

# --- Test: vecadd ---
rm -f "build/vecadd"
test_vecadd="FAIL"

if ! nvcc -arch=native "vecadd.cu" -o "build/vecadd"; then
    status=$?
    echo "Compilation failed for 'vecadd.cu' (exit code $status)."
else
    output="$("./build/vecadd")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Calculate in the CPU and compare. Result: All elements are correct."; then
        test_vecadd="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for vecadd (exit code $run_status)"
    fi
fi


# --- Test: scalevecadd ---
rm -f "build/scalevecadd"
test_scalevecadd="FAIL"

if ! nvcc -arch=native "scalevecadd.cu" -o "build/scalevecadd"; then
    status=$?
    echo "Compilation failed for 'scalevecadd.cu' (exit code $status)."
else
    output="$("./build/scalevecadd")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Calculate in the CPU and compare. Result: All elements are correct."; then
        test_scalevecadd="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for vecadd (exit code $run_status)"
    fi
fi

# --- Consolidated Results ---
ansi_cyan='\033[96m'
ansi_reset='\033[0m'
printf '\n%b=========================\n' "$ansi_cyan"
printf "Consolidated Test Summary\n"
printf "=========================\n"
printf "vecadd: %s\n" "$test_vecadd"
printf "scalevecadd: %s%b\n\n" "$test_scalevecadd" "$ansi_reset"
