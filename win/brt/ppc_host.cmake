# Include from win/tests/CMakeLists.txt before the entry inventory. No install or CTest registration.
if(WIN32 AND NOT RAD_HIP_FOUND AND TARGET rad_core)
  add_executable(brt_ppc_host EXCLUDE_FROM_ALL "${CMAKE_CURRENT_LIST_DIR}/ppc_host.cpp")
  target_link_libraries(brt_ppc_host PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
  add_executable(brt_ppc_fixture EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/win/tests/brt_ppc_fixture.cpp")
  foreach(_ppc_target IN ITEMS brt_ppc_host brt_ppc_fixture)
    target_compile_features(${_ppc_target} PRIVATE cxx_std_20)
    set_target_properties(${_ppc_target} PROPERTIES
                          RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ppc-host")
  endforeach()
  add_custom_target(brt_ppc_host_regression
    COMMAND python -B "${CMAKE_SOURCE_DIR}/win/tests/brt_ppc_host_test.py"
            "$<TARGET_FILE:brt_ppc_host>" "$<TARGET_FILE:brt_ppc_fixture>"
    DEPENDS brt_ppc_host brt_ppc_fixture
    VERBATIM)
endif()
