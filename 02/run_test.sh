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


# --- Test: 02-01 ---
rm -f "build/02-01"
test_02_01="FAIL"

if ! nvcc -arch=native "02-01.cu" -o "build/02-01"; then
    status=$?
    echo "Compilation failed for '02-01.cu' (exit code $status)."
else
    output="$("./build/02-01")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Result: PASS"; then
        test_02_01="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for vecadd (exit code $run_status)"
    fi
fi


# --- Test: 02-02 ---
rm -f "build/02-02"
test_02_02="FAIL"

if ! nvcc -arch=native "02-02.cu" -o "build/02-02"; then
    status=$?
    echo "Compilation failed for '02-02.cu' (exit code $status)."
else
    output="$("./build/02-02")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "C[0] = 3.0, C[last] = 3.0"; then
        test_02_02="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for vecadd (exit code $run_status)"
    fi
fi


# --- Test: 02-03 ---
rm -f "build/02-03"
test_02_03="FAIL"

if ! nvcc -arch=native "02-03.cu" -o "build/02-03"; then
    status=$?
    echo "Compilation failed for '02-03.cu' (exit code $status)."
else
    output="$("./build/02-03")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Todo bien."; then
        test_02_03="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for vecadd (exit code $run_status)"
    fi
fi


# --- Test: 02-04 ---
rm -f "build/02-04"
test_02_04="FAIL"

if ! nvcc -arch=native "02-04.cu" -o "build/02-04"; then
    status=$?
    echo "Compilation failed for '02-04.cu' (exit code $status)."
else
    output="$("./build/02-04")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Input: 0.000000"; then
        test_02_04="PASS"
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
printf "scalevecadd: %s\n" "$test_scalevecadd"
printf "02-01: %s\n" "$test_02_01"
printf "02-02: %s\n" "$test_02_02"
printf "02-03: %s\n" "$test_02_03"
printf "02-04: %s%b\n\n" "$test_02_04" "$ansi_reset"