function(brl_stage_overlay project output)
  file(REAL_PATH "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../.." root)
  find_program(overlay_python NAMES python python3 HINTS "${root}/.toolchain/python" REQUIRED)
  execute_process(COMMAND "${overlay_python}" -I -V OUTPUT_VARIABLE python_version
                  OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  set(home "${root}/plugin/${project}")
  set(helper "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/private_overlay.py")
  set(pairs "${root}/win/upstream/upstream-pairs.tsv")
  set(manifest "${home}/overlay.tsv")
  set(binary "${CMAKE_BINARY_DIR}/plugin/${project}/libr4d_${project}")
  set(stage "${binary}/libr4d")
  if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR OR
     NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL "${home}/libr4d_${project}")
    message(FATAL_ERROR "${project}: expected a separate private overlay build directory")
  endif()
  execute_process(COMMAND "${overlay_python}" -I -B "${helper}" "${project}"
                          "${CMAKE_BINARY_DIR}"
                  RESULT_VARIABLE result OUTPUT_VARIABLE inputs OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT result STREQUAL "0")
    message(FATAL_ERROR "${project}: private overlay review failed")
  endif()
  list(TRANSFORM inputs PREPEND "${root}/")
  file(GLOB overlay_watch CONFIGURE_DEPENDS "${home}/libr4d/*" "${root}/libr4d/*")
  file(GLOB outputs CONFIGURE_DEPENDS "${stage}/*")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               "${helper}" "${manifest}" "${pairs}" ${inputs} ${outputs})
  string(TOUPPER "${CMAKE_BUILD_TYPE}" config)
  file(GENERATE OUTPUT "${binary}/overlay-toolchain.txt" CONTENT
"CMake ${CMAKE_VERSION} ${CMAKE_GENERATOR} ${CMAKE_BUILD_TYPE}
${python_version}
CXX ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${config}}
HIP ${CMAKE_HIP_COMPILER_ID} ${CMAKE_HIP_COMPILER_VERSION} ${CMAKE_HIP_FLAGS} ${CMAKE_HIP_FLAGS_${config}}
GPU ${RAD_GPU_TARGETS}
CPU ${CMAKE_SYSTEM_PROCESSOR}
")
  set(${output} "${stage}" PARENT_SCOPE)
endfunction()
