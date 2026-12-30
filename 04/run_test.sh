#!/usr/bin/env bash

# Treat any reference to an unset (uninitialized) variable as an error, print a message and exit
set -u

# --- Test: 03-01 ---
# rm -f "build/03-01"
# test_03_01="FAIL"

# if ! nvcc -arch=native "03-01.cu" -o "build/03-01"; then
#    status=$?
#    echo "Compilation failed for '03-01.cu' (exit code $status)."
#else
#    output="$("./build/03-01")"
#    run_status=$?
#    printf '%s\n' "$output"

#    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

#    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Comparison result: All elements are correct."; then
#        test_03_01="PASS"
#        echo "-------------------"
#        echo "Test result correct"
#    else
#        echo "---------------------------------------------"
#        echo "Test failed for 03-01 (exit code $run_status)"
#    fi
#fi


# --- Test: version.py ---
test_version="FAIL"

if ! python version.py > /tmp/version_output.txt 2>&1; then
    echo "Execution failed for 'version.py'."
else
    output="$(cat /tmp/version_output.txt)"
    run_status=$?
    printf '%s\n' "$output"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$output" | grep -qF "Todo bien :-)"; then
        test_version="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for version.py (exit code $run_status)"
    fi
fi


# --- Test: 04-01.py ---
test_04_01="FAIL"

if ! python 04-01.py > /tmp/04-01_output.txt 2>&1; then
    echo "Execution failed for '04-01.py'."
else
    output="$(cat /tmp/04-01_output.txt)"
    run_status=$?
    printf '%s\n' "$output"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$output" | grep -qF "MNIST dataset has been downloaded and saved in binary format in data/ directory."; then
        test_04_01="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for 04-01.py (exit code $run_status)"
    fi
fi


# --- Test: 04-02.py ---
# *** Placeholder ***


# --- Test: 04-03.py ---
test_04_03="FAIL"

if ! python 04-03.py > /tmp/04-03_output.txt 2>&1; then
    echo "Execution failed for '04-03.py'."
else
    output="$(cat /tmp/04-03_output.txt)"
    run_status=$?
    printf '%s\n' "$output"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$output" | grep -qF "Backward: dL/dD=14.0, dL/dC=14.0, dL/dA=42.0, dL/dB=28.0"; then
        test_04_03="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for 04-03.py (exit code $run_status)"
    fi
fi

# --- Consolidated Results ---
ansi_cyan='\033[96m'
ansi_reset='\033[0m'
printf '\n%b=========================\n' "$ansi_cyan"
printf "Consolidated Test Summary\n"
printf "=========================\n"
#printf "03-01: $test_03_01\n" "$ansi_reset"
printf "version: $test_version\n"
printf "04-01  : $test_04_01\n" 
test_04_02="*** SKIP ***"
printf "04-02  : $test_04_02\n" 
printf "04-03  : $test_04_03%b\n\n" "$ansi_reset"
