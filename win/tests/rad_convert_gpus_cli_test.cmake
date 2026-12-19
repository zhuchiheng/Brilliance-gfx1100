# Brilliance: rad-convert refuses --gpus on Windows (tools/rad_convert.cpp, main's note: conversion
# on Windows touches no card). The refusal is made while the command line is read, so no input is
# opened: the input named here does not exist, and no output may appear. The test's ENVIRONMENT
# hides every device from HIP (HIP_VISIBLE_DEVICES=-1), as rad-convert itself does at start.
#   cmake -DEXE=<rad-convert.exe> -DWORK=<scratch folder> -P rad_convert_gpus_cli_test.cmake
if(NOT EXE OR NOT WORK)
  message(FATAL_ERROR "usage: cmake -DEXE=<rad-convert.exe> -DWORK=<folder> -P rad_convert_gpus_cli_test.cmake")
endif()
if(NOT "$ENV{HIP_VISIBLE_DEVICES}" STREQUAL "-1")
  message(FATAL_ERROR "HIP_VISIBLE_DEVICES must be -1 (the test's ENVIRONMENT): this test uses no card")
endif()

string(RANDOM LENGTH 12 run_id)
set(WORK "${WORK}/${run_id}")
file(MAKE_DIRECTORY "${WORK}/home")
set(missing "${WORK}/no-such-checkpoint")
set(out "${WORK}/out.rad")
set(reason "--gpus: rad-convert uses no GPU on Windows")

function(run_convert expected_code want_reason)
  execute_process(COMMAND "${EXE}" ${ARGN}
                  RESULT_VARIABLE code OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
  string(FIND "${stderr}" "${reason}" at)
  if(want_reason)
    set(ok_reason TRUE)
    if(at EQUAL -1)
      set(ok_reason FALSE)
    endif()
  else()
    set(ok_reason TRUE)
    if(NOT at EQUAL -1)
      set(ok_reason FALSE)
    endif()
  endif()
  if(NOT code STREQUAL "${expected_code}" OR NOT ok_reason OR EXISTS "${out}")
    message(FATAL_ERROR "rad-convert ${ARGN} exited ${code}; expected ${expected_code}, the --gpus "
                        "reason ${want_reason}, and no ${out}\nstdout:\n${stdout}\nstderr:\n${stderr}")
  endif()
  message(STATUS "rad-convert ${ARGN} exited ${code}\n${stderr}")
endfunction()

# Refused before the input, after it, with no list, and beside --cpu (which forces the host path
# elsewhere and does not make --gpus acceptable here).
run_convert(2 TRUE --gpus 0 "${missing}" -o "${out}")
run_convert(2 TRUE "${missing}" -o "${out}" --gpus 0,1)
run_convert(2 TRUE --gpus)
run_convert(2 TRUE --cpu --gpus 0 "${missing}" -o "${out}")
# Control: the same command line without --gpus and -o stops at the usage, not with the --gpus reason.
run_convert(2 FALSE --cpu "${missing}")
