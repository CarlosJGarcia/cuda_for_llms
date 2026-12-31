#!/usr/bin/env bash

# Treat any reference to an unset (uninitialized) variable as an error, print a message and exit
set -u

# --- Test: 03-01 ---
rm -f "build/03-01"
test_03_01="FAIL"

if ! nvcc -arch=native "03-01.cu" -o "build/03-01"; then
    status=$?
    echo "Compilation failed for '03-01.cu' (exit code $status)."
else
    output="$("./build/03-01")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Comparison result: All elements are correct."; then
        test_03_01="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for 03-01 (exit code $run_status)"
    fi
fi


if ! nvcc -arch=native "03-02.cu" -o "build/03-02"; then
    status=$?
    echo "Compilation failed for '03-02.cu' (exit code $status)."
else
    output="$("./build/03-02")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Comparison result: All elements are correct."; then
        test_03_02="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for 03-02 (exit code $run_status)"
    fi
fi


if ! nvcc -arch=native "03-03.cu" -o "build/03-03"; then
    status=$?
    echo "Compilation failed for '03-03.cu' (exit code $status)."
else
    output="$("./build/03-03")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Comparison result: All elements are correct."; then
        test_03_03="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for 03-03 (exit code $run_status)"
    fi
fi


if ! nvcc -arch=native "03-04.cu" -o "build/03-04"; then
    status=$?
    echo "Compilation failed for '03-04.cu' (exit code $status)."
else
    output="$("./build/03-04")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Comparison result: All elements are correct."; then
        test_03_04="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for 03-04 (exit code $run_status)"
    fi
fi


if ! nvcc -arch=native "03-05.cu" -o "build/03-05"; then
    status=$?
    echo "Compilation failed for '03-05.cu' (exit code $status)."
else
    output="$("./build/03-05")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Comparison result: All elements are correct."; then
        test_03_05="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for 03-05 (exit code $run_status)"
    fi
fi


if ! nvcc -arch=native "03-06.cu" -o "build/03-06"; then
    status=$?
    echo "Compilation failed for '03-06.cu' (exit code $status)."
else
    output="$("./build/03-06")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Comparison result: All elements are correct."; then
        test_03_06="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for 03-06 (exit code $run_status)"
    fi
fi

# --- Test: 03-07 ---
rm -f "build/03-07"
test_03_07="FAIL"

if ! nvcc -arch=native "03-07.cu" -o "build/03-07"; then
    status=$?
    echo "Compilation failed for '03-07.cu' (exit code $status)."
else
    output="$("./build/03-07")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Comparison result: All elements are correct."; then
        test_03_07="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for 03-07 (exit code $run_status)"
    fi
fi

# --- Test: 03-08 ---
rm -f "build/03-08"
test_03_08="FAIL"

if ! nvcc -arch=native "03-08.cu" -o "build/03-08"; then
    status=$?
    echo "Compilation failed for '03-08.cu' (exit code $status)."
else
    output="$("./build/03-08")"
    run_status=$?
    printf '%s\n' "$output"

    clean_output="$(printf '%s\n' "$output" | sed -E 's/\x1B\[[0-9;]*[mK]//g')"

    if [ "$run_status" -eq 0 ] && printf '%s\n' "$clean_output" | grep -qF "Comparison result: All elements are correct."; then
        test_03_08="PASS"
        echo "-------------------"
        echo "Test result correct"
    else
        echo "---------------------------------------------"
        echo "Test failed for 03-08 (exit code $run_status)"
    fi
fi


# --- Consolidated Results ---
ansi_cyan='\033[96m'
ansi_reset='\033[0m'
printf '\n%b=========================\n' "$ansi_cyan"
printf "Consolidated Test Summary\n"
printf "=========================\n"
printf "03-01: $test_03_01\n"
printf "03-02: $test_03_02\n"
printf "03-03: $test_03_03\n"
printf "03-04: $test_03_04\n"
printf "03-05: $test_03_05\n"
printf "03-06: $test_03_06\n"
printf "03-07: $test_03_07\n"
printf "03-08: $test_03_08%b\n\n" "$ansi_reset"
