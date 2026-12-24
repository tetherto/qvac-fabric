cmake_minimum_required(VERSION 3.14)

if(NOT EXISTS "${TEST_EXE}" OR NOT EXISTS "${DEVICE_EXE}" OR NOT SKIP_MARKER)
    message(FATAL_ERROR "Set TEST_EXE to test-backend-ops, DEVICE_EXE to test-vulkan-q8-wmma and SKIP_MARKER")
endif()

# The case counts below are written for the 40-CU Radeon 8060S; any other device, or none, skips.
set(target_device "Radeon 8060S")
set(no_device_status 2)
execute_process(COMMAND "${DEVICE_EXE}" --device RESULT_VARIABLE status OUTPUT_VARIABLE device ERROR_VARIABLE device)
string(STRIP "${device}" device)
if(status STREQUAL "${no_device_status}" OR (status STREQUAL "0" AND NOT device MATCHES "${target_device}"))
    message(FATAL_ERROR "${SKIP_MARKER}: ${device}")
elseif(NOT status STREQUAL "0")
    message(FATAL_ERROR "device probe exited with ${status}: ${device}")
endif()
message(STATUS "${device}")

# Each route is mandatory here: without these, a case whose device probe says no passes (BF16) or skips (routed pair, MoE combine),
# and the small-K route has no device probe at all.
set(ENV{GGML_TEST_VK_REQUIRE_SMALL_K} 1)
set(ENV{GGML_TEST_VK_REQUIRE_BF16_F16_MM} 1)
set(ENV{GGML_TEST_VK_REQUIRE_MMID_ROUTED_PAIR} 1)
set(ENV{GGML_TEST_VK_REQUIRE_MOE_HC_COMBINE} 1)

# Each case asserts its own dispatch counter, so a case that ran to OK proves its route fired; a skipped case prints no OK line.
function(check_route name op filter minimum)
    set(args test -b Vulkan0 -o ${op})
    if(NOT filter STREQUAL "")
        list(APPEND args -p "${filter}")
    endif()
    execute_process(COMMAND "${TEST_EXE}" ${args} RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE log)
    string(REGEX MATCHALL "\n  ${op}\\([^\n]*1;32mOK" passed "${log}")
    list(LENGTH passed count)
    if(NOT status STREQUAL "0" OR count LESS minimum)
        message(FATAL_ERROR "${name}: exit ${status}, ${count} ${op} cases passed, expected at least ${minimum}\n${log}")
    endif()
    message(STATUS "${name}: ${count} ${op} cases passed")
endfunction()

check_route("BF16 weights as an F16 GEMM" MUL_MAT "values=" 1)
check_route("Q6_K small-K expert mat-vec" MUL_MAT_ID "small_k=1" 1)
check_route("GLU into the mat-vec" SWIGLU_MATVEC "" 1)
check_route("routed MUL_MAT_ID pair" MUL_MAT_ID_ROUTED_PAIR "" 1)
check_route("MoE combine into the HC post" MOE_HC_COMBINE "" 1)

# a batch of 65 to 127 columns gives a short weight fewer row tiles than compute units, so its K must be split like that of
# narrower and wider batches
function(check_split_k filter)
    set(ENV{GGML_VK_PIPELINE_STATS} split_k_reduce)
    execute_process(COMMAND "${TEST_EXE}" test -b Vulkan0 -o MUL_MAT -p "${filter}"
                    RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE log)
    unset(ENV{GGML_VK_PIPELINE_STATS})
    if(NOT status STREQUAL "0" OR NOT log MATCHES "1;32mOK" OR NOT log MATCHES "split_k_reduce")
        message(FATAL_ERROR "split K at ${filter}: exit ${status}\n${log}")
    endif()
    message(STATUS "split K at ${filter}: reduce pass compiled")
endfunction()

check_split_k("m=260,n=96,k=8192")
