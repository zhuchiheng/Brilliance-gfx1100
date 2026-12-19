# Brilliance (BRT W1): radiance --list-cards decides the runtime host's private implementation
# selector (BRL_BRT_PRIVATE_IMPL, win/brt/brt.h) at its own process entry, before the command line
# is read and before any HIP call (core/main.cpp, list_cards_hosted). The real radiance.exe, one
# process a case:
#   - unset: the answer, byte for byte, on stdout and in --out's file (host build);
#   - a value it does not take (`bogus`, `Reference`, `reference ` with a space) and `candidate`,
#     which this build cannot run: exit 2 with the reason on stderr, nothing on stdout, no FILE and
#     no FILE.part, with and without --out, and before the usage of a malformed command line;
#   - a malformed command line with no selector: exit 2 with the usage and no file;
#   - --send-ctrl-break and --service-config stay outside the host: a refused selector changes
#     neither helper's own usage answer.
# No card is ever asked. The test's ENVIRONMENT hides every device from HIP (HIP_VISIBLE_DEVICES=-1),
# and in a HIP build (HIP=ON) the cases that would reach the HIP runtime (the card list) are
# skipped and said so: only refusals made before the first HIP call run there.
#   cmake -DEXE=<radiance.exe> -DWORK=<scratch folder> -DHIP=<ON|OFF> -P list_cards_selector_cli_test.cmake
cmake_minimum_required(VERSION 3.20)
if(NOT EXE OR NOT WORK OR NOT DEFINED HIP)
  message(FATAL_ERROR "usage: cmake -DEXE=<radiance.exe> -DWORK=<folder> -DHIP=<ON|OFF> "
                      "-P list_cards_selector_cli_test.cmake")
endif()
if(NOT EXISTS "${EXE}")
  message(FATAL_ERROR "no radiance at ${EXE}")
endif()
if(NOT "$ENV{HIP_VISIBLE_DEVICES}" STREQUAL "-1")
  message(FATAL_ERROR "HIP_VISIBLE_DEVICES must be -1 (the test's ENVIRONMENT): this test uses no card")
endif()
# A host build has no HIP runtime beside it. One that does is a HIP build whatever HIP says, and the
# reference's cases would ask HIP: refuse to run them rather than probe.
get_filename_component(exe_dir "${EXE}" DIRECTORY)
if(NOT HIP AND EXISTS "${exe_dir}/amdhip64_7.dll")
  message(FATAL_ERROR "HIP=${HIP}, but ${exe_dir} carries amdhip64_7.dll: pass -DHIP=ON for a HIP build "
                      "(its HIP-reaching cases are then skipped)")
endif()

string(RANDOM LENGTH 12 run_id)
set(WORK "${WORK}/${run_id}")
file(MAKE_DIRECTORY "${WORK}")
set(sel BRL_BRT_PRIVATE_IMPL)
set(answer "error no HIP runtime in this build\n")
string(HEX "${answer}" answer_hex)
set(usage "usage: radiance --list-cards")
set(why_retired "radiance --list-cards: BRL_BRT_PRIVATE_IMPL is retired")
set(passed 0)
set(skipped 0)

# One radiance run with the selector set to `value` (UNSET: not in the environment). Sets rc, out
# (stdout, carriage returns dropped: the C runtime's text mode adds them on the console) and err in
# the caller's scope.
function(run_rad value)
  if(value STREQUAL "UNSET")
    unset(ENV{${sel}})
  else()
    set(ENV{${sel}} "${value}")
  endif()
  execute_process(COMMAND "${EXE}" ${ARGN}
                  RESULT_VARIABLE code OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
  unset(ENV{${sel}})
  string(REPLACE "\r" "" stdout "${stdout}")
  string(REPLACE "\r" "" stderr "${stderr}")
  set(rc "${code}" PARENT_SCOPE)
  set(out "${stdout}" PARENT_SCOPE)
  set(err "${stderr}" PARENT_SCOPE)
endfunction()

function(fail what)
  message(FATAL_ERROR "${what}\n  exit: ${rc}\n  stdout:\n${out}\n  stderr:\n${err}")
endfunction()

function(pass what)
  math(EXPR n "${passed} + 1")
  set(passed ${n} PARENT_SCOPE)
  message(STATUS "pass: ${what}")
endfunction()

function(skip what)
  math(EXPR n "${skipped} + 1")
  set(skipped ${n} PARENT_SCOPE)
  message(STATUS "skip (HIP build: the case would ask the HIP runtime): ${what}")
endfunction()

function(contains text part result)
  string(FIND "${text}" "${part}" at)
  if(at EQUAL -1)
    set(${result} FALSE PARENT_SCOPE)
  else()
    set(${result} TRUE PARENT_SCOPE)
  endif()
endfunction()

# stderr says nothing of a refusal: no selector reason, no lazy gate, no usage.
function(quiet text result)
  set(ok TRUE)
  foreach(part "BRL_BRT_PRIVATE_IMPL" "E brt:" "${usage}" "radiance takes its settings")
    string(FIND "${text}" "${part}" at)
    if(NOT at EQUAL -1)
      set(ok FALSE)
    endif()
  endforeach()
  set(${result} ${ok} PARENT_SCOPE)
endfunction()

# Neither FILE nor FILE.part exists.
function(no_file file what)
  if(EXISTS "${file}" OR EXISTS "${file}.part")
    fail("${what}: ${file} or its .part was written")
  endif()
endfunction()

# ---------------------------------------------------------------- the reference: the answer as before
foreach(value UNSET)
  set(what "--list-cards, selector ${value}")
  if(HIP)
    skip("${what}")
  else()
    run_rad(${value} --list-cards)
    quiet("${err}" ok_err)
    if(NOT rc STREQUAL "0" OR NOT out STREQUAL "${answer}" OR NOT ok_err)
      fail("${what}: expected exit 0, exactly the answer on stdout, no refusal or usage on stderr")
    endif()
    pass("${what}")
  endif()

  set(file "${WORK}/cards ${value}.txt")
  set(what "--list-cards --out FILE, selector ${value}")
  if(HIP)
    skip("${what}")
  else()
    run_rad(${value} --list-cards --out "${file}")
    set(text "")
    if(EXISTS "${file}")
      file(READ "${file}" text HEX)
    endif()
    quiet("${err}" ok_err)
    if(NOT rc STREQUAL "0" OR NOT out STREQUAL "" OR NOT ok_err OR NOT text STREQUAL "${answer_hex}"
       OR EXISTS "${file}.part")
      string(CONCAT msg "${what}: expected exit 0, nothing printed, exactly the answer in FILE (LF), "
                        "no .part; FILE held [${text}]")
      fail("${msg}")
    endif()
    pass("${what}")
  endif()
endforeach()

# ---------------------------------------------------------------- refused selections, before HIP
# Each value with no --out, with --out, and ahead of a malformed command line (the selection is
# decided first, so the reason is the selector's, not the usage).
foreach(value reference bogus Reference "reference " candidate)
  set(why "${why_retired}")
  set(file "${WORK}/refused ${value}.txt")
  foreach(shape plain out malformed)
    if(shape STREQUAL "plain")
      set(args --list-cards)
    elseif(shape STREQUAL "out")
      set(args --list-cards --out "${file}")
    else()
      set(args --list-cards --out "${file}" --json)
    endif()
    set(what "--list-cards (${shape}), selector '${value}'")
    run_rad("${value}" ${args})
    contains("${err}" "${why}" has_why)
    contains("${err}" "${usage}" has_usage)
    contains("${err}" "E brt:" has_gate)
    if(NOT rc STREQUAL "2" OR NOT out STREQUAL "" OR NOT has_why OR has_usage OR has_gate)
      string(CONCAT msg "${what}: expected exit 2, nothing on stdout, and the entry's reason on "
                        "stderr\n  [${why}]\n  (not the usage, not the lazy gate's E brt:)")
      fail("${msg}")
    endif()
    no_file("${file}" "${what}")
    pass("${what}")
  endforeach()
endforeach()

# ---------------------------------------------------------------- malformed command lines, reference
# The usage is answered before any HIP call, so these run in a HIP build too.
set(file "${WORK}/malformed.txt")
set(i 0)
foreach(line "--json" "--out" "--for-pid;4" "--out;${file};--for-pid;x" "--out;${file};--out;${file}"
             "--for-pid;0;--out;${file}")
  math(EXPR i "${i} + 1")
  foreach(value UNSET)
    set(what "--list-cards ${line} (case ${i}), selector ${value}")
    run_rad(${value} --list-cards ${line})
    contains("${err}" "${usage}" has_usage)
    contains("${err}" "BRL_BRT_PRIVATE_IMPL" has_sel)
    if(NOT rc STREQUAL "2" OR NOT out STREQUAL "" OR NOT has_usage OR has_sel)
      fail("${what}: expected exit 2 with the usage on stderr and nothing on stdout")
    endif()
    no_file("${file}" "${what}")
    pass("${what}")
  endforeach()
endforeach()

# ---------------------------------------------------------------- the other helpers stay outside
# Neither touches a card and neither starts the host: a refused selection leaves their own answers.
foreach(value UNSET reference candidate bogus)
  set(what "--send-ctrl-break with no PID, selector ${value}")
  run_rad(${value} --send-ctrl-break)
  contains("${err}" "usage: radiance --send-ctrl-break PID" has_usage)
  contains("${out}${err}" "BRL_BRT_PRIVATE_IMPL" has_sel)
  if(NOT rc STREQUAL "1" OR NOT has_usage OR has_sel)
    fail("${what}: expected its own usage, exit 1, and no selector refusal")
  endif()
  pass("${what}")

  set(what "--service-config with nothing to set, selector ${value}")
  run_rad(${value} --service-config)
  contains("${err}" "radiance --service-config: " has_own)
  contains("${out}${err}" "BRL_BRT_PRIVATE_IMPL" has_sel)
  if(NOT rc STREQUAL "2" OR NOT has_own OR has_sel)
    fail("${what}: expected its own refusal, exit 2, and no selector refusal")
  endif()
  pass("${what}")
endforeach()

file(REMOVE_RECURSE "${WORK}")
message(STATUS "list_cards_selector_cli_test: ${passed} passed, ${skipped} skipped (HIP=${HIP})")
# Two queries, 5 refused values x 3 forms, 6 malformed inputs, 4 values x 2 helpers.
if(HIP)
  if(NOT passed EQUAL 29 OR NOT skipped EQUAL 2)
    message(FATAL_ERROR "expected 29 passes and 2 device-query skips")
  endif()
elseif(NOT passed EQUAL 31 OR NOT skipped EQUAL 0)
  message(FATAL_ERROR "expected 31 host passes without skips")
endif()
