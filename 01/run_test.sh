#!/usr/bin/env bash

# Treat any reference to an unset (uninitialized) variable as an error, print a message and exit
set -u

# --- Test: inc ---
rm -f "build/inc"
test_inc="FAIL"

if ! nvcc -arch=native "inc.cu" -o "build/inc"; then
    status=$?
    echo "Compilation failed for 'inc.cu' (exit code $status)."
else
    output="$("./build/inc")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "++n = 2"; then
        test_inc="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for inc (exit code $run_status)"
    fi
fi


# --- Test: size ---
rm -f "build/size"
test_size="FAIL"

if ! nvcc -arch=native "size.cu" -o "build/size"; then
    status=$?
    echo "Compilation failed for 'size.cu' (exit code $status)."
else
    output="$("./build/size")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "The size of a float is 4 bytes"; then
        test_size="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for size (exit code $run_status)"
    fi
fi


# --- Consolidated Results ---
ansi_cyan='\033[96m'
ansi_reset='\033[0m'
printf '\n%b=========================\n' "$ansi_cyan"
printf "Consolidated Test Summary\n"
printf "=========================\n"
printf "inc: %s\n" "$test_inc"
printf "size: %s%b\n\n" "$test_size" "$ansi_reset"