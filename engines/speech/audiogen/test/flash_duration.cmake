execute_process(
    COMMAND "${CLI}" --models missing --out x.wav --prompt test --duration 601
    RESULT_VARIABLE status ERROR_VARIABLE error)
if(NOT status STREQUAL "1" OR NOT error MATCHES "Expected 1[.][.]600, got 601")
    message(FATAL_ERROR "Expected rejection before model loading. Got ${status} ${error}")
endif()
