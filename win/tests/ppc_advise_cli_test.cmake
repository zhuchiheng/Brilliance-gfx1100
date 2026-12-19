# Brilliance: radiance --ppc-advise DIR --config FILE [--json] (core/main.cpp, core/ppc/advise.h),
# on the refusals its command line makes before the advisor reads the machine (advise_main's
# machine_read): --config missing, with and without --json; a profile naming two models, in either
# order of the flags; and the flag with no folder, which is not --ppc-advise at all. The profiles
# are written here and name containers that do not exist; none is opened. The test's ENVIRONMENT
# selects the host backend (BRILLIANCE_DEVICE=host) with HIP hidden.
#   cmake -DEXE=<radiance.exe> -DWORK=<scratch folder> -P ppc_advise_cli_test.cmake
if(NOT EXE OR NOT WORK)
  message(FATAL_ERROR "usage: cmake -DEXE=<radiance.exe> -DWORK=<folder> -P ppc_advise_cli_test.cmake")
endif()
if(NOT "$ENV{BRILLIANCE_DEVICE}" STREQUAL "host" OR NOT "$ENV{HIP_VISIBLE_DEVICES}" STREQUAL "-1")
  message(FATAL_ERROR "BRILLIANCE_DEVICE=host and HIP_VISIBLE_DEVICES=-1 are required (the test's "
                      "ENVIRONMENT): this test uses no card")
endif()

string(RANDOM LENGTH 12 run_id)
set(WORK "${WORK}/${run_id}")
set(figures "${WORK}/figures")
file(MAKE_DIRECTORY "${figures}")
set(two "${WORK}/two-models.yaml")
file(WRITE "${two}" "models:\n  a:\n    model: a.rad\n  b:\n    model: b.rad\n")

function(run_radiance expected_code expected_message)
  execute_process(COMMAND "${EXE}" ${ARGN}
                  RESULT_VARIABLE code OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
  string(FIND "${stderr}" "${expected_message}" match)
  if(NOT code STREQUAL "${expected_code}" OR match EQUAL -1)
    message(FATAL_ERROR "radiance ${ARGN} exited ${code}; expected ${expected_code} and "
                        "'${expected_message}'\nstdout:\n${stdout}\nstderr:\n${stderr}")
  endif()
  message(STATUS "radiance ${ARGN} exited ${code}\n${stderr}")
endfunction()

set(needs_config "--ppc-advise DIR needs --config FILE")
run_radiance(2 "${needs_config}" --ppc-advise "${figures}")
# --json is taken after --ppc-advise (a flag radiance otherwise refuses), and the --config refusal stands.
run_radiance(2 "${needs_config}" --ppc-advise "${figures}" --json)

set(one_model "--ppc-advise reads a profile of one model; the file names 2")
run_radiance(2 "${one_model}" --ppc-advise "${figures}" --config "${two}")
run_radiance(2 "${one_model}" --config "${two}" --ppc-advise "${figures}" --json)

# With no folder after it the flag is not --ppc-advise: the whole command line is refused as flags.
run_radiance(2 "radiance takes its settings from a YAML file" --ppc-advise)
