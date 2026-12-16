function(brl_register_plugin_tests)
  get_property(_plugins GLOBAL PROPERTY BRL_SHIPPED_PLUGINS)
  add_dependencies(shipped_plugins_test ${_plugins})
  if(TARGET rad_suite_core)
    add_dependencies(rad_suite_core radtest_quant rad-schemas)
    foreach(variant IN ITEMS vanilla untagged magic short probe batch padding badabi badlayout)
      add_dependencies(rad_suite_core radtest_${variant})
      add_test(NAME plugin_schema_refusal_${variant} COMMAND ${CMAKE_COMMAND}
        "-DTOOL=$<TARGET_FILE:rad-schemas>" "-DPLUGIN=$<TARGET_FILE:radtest_${variant}>"
        -DVARIANT=${variant} -P ${CMAKE_CURRENT_SOURCE_DIR}/plugin_schema_refusal.cmake)
      set_tests_properties(plugin_schema_refusal_${variant} PROPERTIES LABELS "host;unit;fast")
    endforeach()
  endif()
endfunction()

macro(brl_oot_environment)
  # Brilliance: the PATH above cannot be built that way here. A Windows PATH is a ;-list, so in a
  # test's ENVIRONMENT (itself a ;-list) the entry ended at the configure shell's first folder, and
  # the ROCm folders were joined with `:`, which Windows does not split on: the script's `sh` saw no
  # usable PATH and found no `uname` or `rm`, whatever the shell running ctest had. So: `sh` by its
  # full path (BRL_SH, Git for Windows' usr\bin, as vendor_sums below), and the test's own PATH with
  # that folder and then the ROCm root's tools put first. Git's tools must come before System32,
  # whose sort.exe and find.exe are other programs. Without BRL_SH the test is not registered: the
  # tree has no other POSIX shell.
  set(RAD_OOT_ENV "")
  set(RAD_OOT_PATH "")
  if(BRL_SH)
    get_filename_component(_brl_sh_dir "${BRL_SH}" DIRECTORY)
    list(APPEND RAD_OOT_PATH "PATH=path_list_prepend:${_brl_sh_dir}")
  endif()
  if(RAD_HIP_FOUND AND RAD_HIP_RUNTIME)
    set(RAD_OOT_ENV "ROCM_PATH=${RAD_OOT_ROCM}" "HIP_PATH=${RAD_OOT_ROCM}")
    list(APPEND RAD_OOT_PATH "PATH=path_list_prepend:${RAD_OOT_ROCM}/lib/llvm/bin"
                             "PATH=path_list_prepend:${RAD_OOT_ROCM}/bin")
  endif()
  set(RAD_OOT_SH "${BRL_SH}")
endmacro()

function(brl_finalize_tests)
  # These uninstalled tests use __FILE__ as an actual path to source-tree fixtures.
  set_property(TARGET rad_suite_format rad_suite_e2e rad_suite_text
               PROPERTY BRL_TEST_SOURCE_PATH ON)
  # Brilliance: `sh` by its full path, Git for Windows' usr\bin, with that folder first on the test's
  # PATH: ctest finds a bare `sh` only when the shell that runs it has Git's tools on PATH, and the
  # script's `find`, `sort` and `sha256sum` must be the ones beside that `sh` -- from a PowerShell
  # PATH, System32 comes first, and its find.exe is another tool entirely (found in an
  # upstream merge's host suite). BRL_SH is the sh win/cmake/RadWindows.cmake finds; without it the test is not
  # registered, as the tree has no other POSIX shell.
  if(BRL_SH)
    get_filename_component(_brl_sh_dir "${BRL_SH}" DIRECTORY)
    add_test(NAME vendor_sums
             COMMAND ${BRL_SH} ${CMAKE_CURRENT_SOURCE_DIR}/vendor_sums.sh ${CMAKE_SOURCE_DIR})
    set_tests_properties(vendor_sums PROPERTIES LABELS "fast;unit" TIMEOUT ${RAD_TEST_TIMEOUT}
                         ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_brl_sh_dir}")
  endif()

  # Brilliance: EVERY CATCH IN THE SHIPPED CODE CAN RETURN. AMD clang 24 was seen to compile a catch
  # funclet whose every exit is a trap (the server_test note above), which turns a caught exception
  # into a crash. win/tools/scan_catch_funclets.py lists any funclet with neither a return nor a
  # rethrow over the objects of the engine, the tools and every plugin -- not the tests, where the
  # known instance lives -- so a compiler update or a code change that brings the miscompile into
  # production fails here instead of in a server.
  get_filename_component(_brl_llvm_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
  find_program(BRL_OBJDUMP llvm-objdump HINTS "${_brl_llvm_dir}" NO_DEFAULT_PATH)
  find_program(BRL_PYTHON NAMES python HINTS "${CMAKE_SOURCE_DIR}/.toolchain/python" NO_DEFAULT_PATH)
  if(BRL_OBJDUMP AND BRL_PYTHON)
    add_test(NAME catch_funclets
             COMMAND ${BRL_PYTHON} -I ${CMAKE_SOURCE_DIR}/win/tools/scan_catch_funclets.py ${BRL_OBJDUMP}
                     ${CMAKE_BINARY_DIR}/core ${CMAKE_BINARY_DIR}/vendor ${CMAKE_BINARY_DIR}/tools
                     ${CMAKE_BINARY_DIR}/arch ${CMAKE_BINARY_DIR}/libavx ${CMAKE_BINARY_DIR}/libref
                     ${CMAKE_BINARY_DIR}/libquant ${CMAKE_BINARY_DIR}/libr4d ${CMAKE_BINARY_DIR}/libgeneric ${CMAKE_BINARY_DIR}/plugin
                     ${CMAKE_BINARY_DIR}/CMakeFiles/brl_compat.dir ${CMAKE_BINARY_DIR}/CMakeFiles/brl_os.dir)
    set_tests_properties(catch_funclets PROPERTIES LABELS "unit" TIMEOUT 900)
  endif()

  # Brilliance: a Windows build without the pinned FFmpeg (win/setup.ps1, .toolchain\ffmpeg) encodes
  # no picture and no video, and the cases that check a finished one cannot pass; disabled rather than
  # dropped, so ctest lists them as not run. With it (the default since 2026-11-17) they run and pass.
  if(NOT RAD_FFMPEG_FOUND)
    set_tests_properties(images_test videos_test PROPERTIES DISABLED TRUE)
  endif()


  # Brilliance: the unit entries whose timing checks hold alone but not beside a parallel ctest on
  # this machine (16 cores, 32 threads) run alone, so the checks keep measuring the tests themselves
  # and stay as strict as they are. Threads sharing a core with other tests' threads, at the all-core
  # clock, are charged more CPU time and more cycles for the same work; a thread that yields in a loop
  # until another thread gets round to it is charged for the whole wait. Two kinds of check:
  #   - the CPU-time budget (RAD_TEST_CPU_BUDGET, rad_test.h), on every entry. Run alone here are the
  #     entries it has failed in a parallel run and those over 40% of their budget at -j 16, where
  #     -j 32 has been seen to double a binary's CPU time. Measured: gbnf_test_shard2 7.4 s alone
  #     (budget 10), 12.7 s at -j 8 (2026-11-16); quant_ggml_test 24.0 s alone, 25.4 s at -j 8
  #     (2026-11-16); gbnf_test_shard0 5.2 s alone, 10.2 s at -j 32 (2026-11-19); lora_test 10.34 s
  #     beside a HIP build (2026-11-19; 1.9 s at -j 16); server_test 13.59 s at -j 32 (2026-11-20;
  #     1.0 s at -j 16, 2.7 s wall alone): both have threads that yield in a loop while they wait.
  #     At -j 16 on 2026-11-20: gbnf_test_shard1 6.4 s, gbnf_test_shard3 4.5 s,
  #     bailing_hybrid_arch_test 5.2 s, shape_test 4.6 s, each against 10. At -j 32 on 2026-12-11
  #     (suites run at every logical processor since that day): ernie55_test failed at 10.08 s, then
  #     10.70 and 11.72 s against 10 (4.8-5.0 s alone); glm5next_test 19.5 and 19.7 s against 20;
  #     arch_test 10.9 and 11.7 s against 15.
  #   - a ratio or bound of cycles or wall time inside a unit case (perf_ cases already run alone in
  #     <bin>_perf). On Windows radtest::work() counts the thread's cycles (work_counter.h), not
  #     instructions, so a neighbour on the core moves it: trigger_test (scanner work linear in the
  #     stream; a lazy grammar's waiting work, 1.44 against 1.25 at -j 24 on 2026-11-20, 1.00 alone),
  #     stream_test (a drain's work against long stop strings), tokenizer_perf_test (the encoder's
  #     work: linear, a fraction of the reference's, a resent turn's), gbnf_test's mask against a
  #     vocabulary pass and its 2 s compile bound (all four shards, with the budgets above),
  #     chatparse_test (re-read bytes in wall time), sched_test (1000 lookups against the index's
  #     build) and runtime_test (rad_issue's cost per call).
  # What they add to the suite's wall time is their own, about 30 s at -j 16's figures.
  # Left beside the others: transport_test's 4-9 s window is a deadline the server keeps, not a
  # cost; the tests that wait on a deadline (images_test, place_test, speech_stream_test) check what
  # happened, not how long it took.
  set_tests_properties(
    # CPU-time budgets
    gbnf_test_shard0 gbnf_test_shard1 gbnf_test_shard2 gbnf_test_shard3 quant_ggml_test
    lora_test server_test bailing_hybrid_arch_test shape_test ernie55_test glm5next_test arch_test
    # cycle and wall-time checks in unit cases
    trigger_test stream_test tokenizer_perf_test chatparse_test sched_test runtime_test
    PROPERTIES RUN_SERIAL TRUE)
endfunction()
