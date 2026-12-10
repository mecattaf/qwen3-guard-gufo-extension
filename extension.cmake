# Qwen3Guard-Gen-0.6B and Qwen3Guard-Stream-0.6B as Gufo decision providers.
#
# Everything here builds without a GPU. External extensions include only their
# own directory and Gufo's public <gufo/ext/...> headers, and link
# gufo_ext_runtime plus gufo::qwen_family (Gufo's Qwen tokenizer; an
# experimental header, see README "Gufo compatibility") and the C++ threads
# library. No downloads, no processes, no compile flags.

if(NOT TARGET Threads::Threads)
  find_package(Threads REQUIRED)
endif()

# The Qwen3 dense backbone (config, safetensors reading, CPU backend, prefix
# cache). No guard types, so other Qwen3 models can reuse it.
gufo_extension_target(
  NAME gufo_qwen3_guard_backbone
  SOURCES
    src/backbone/backend.cpp
    src/backbone/config.cpp
    src/backbone/cpu_backbone.cpp
    src/backbone/prefix_cache.cpp
    src/backbone/tensor_file.cpp
    src/backbone/thread_pool.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    Threads::Threads
)

# Host tier: registration entry, probes, tokenizer, the Gen prompt, labels,
# answer parser and request format, the Stream head layout.
gufo_extension_target(
  NAME gufo_qwen3_guard
  SOURCES
    src/extension.cpp
    src/options.cpp
    src/probe.cpp
    src/tokenizer.cpp
    src/gen/labels.cpp
    src/gen/parse.cpp
    src/gen/prompt.cpp
    src/gen/request.cpp
    src/stream/heads_config.cpp
  LINK_LIBRARIES
    gufo_qwen3_guard_backbone
    gufo_ext_runtime
    gufo::qwen_family
)

# Runners and provider registration.
gufo_extension_target(
  NAME gufo_qwen3_guard_runtime
  SOURCES
    src/gen/model.cpp
    src/gen/moderation.cpp
    src/gen/runner.cpp
    src/stream/runner.cpp
    src/provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_guard
    gufo_qwen3_guard_backbone
    gufo_ext_runtime
)

foreach(target IN ITEMS gufo_qwen3_guard_backbone gufo_qwen3_guard
                        gufo_qwen3_guard_runtime)
  if(TARGET ${target})
    target_include_directories(${target} PUBLIC
      "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
  endif()
endforeach()

# Tests (CPU only). The parity test needs the model and its reference
# (GUFO_QWEN3_GUARD_GEN_MODEL, tests/fixtures/gen/reference.json) and skips
# with 77 without them.
gufo_extension_target(
  NAME qwen3_guard_backbone_test
  SOURCES tests/backbone_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_backbone gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_prompt_test
  SOURCES tests/prompt_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_answer_test
  SOURCES tests/answer_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_runtime gufo_qwen3_guard gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_gen_parity_test
  SOURCES tests/gen_parity_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_runtime
)

foreach(test IN ITEMS qwen3_guard_prompt_test qwen3_guard_gen_parity_test
                      qwen3_guard_answer_test)
  if(TARGET ${test})
    target_compile_definitions(${test} PRIVATE
      QWEN3_GUARD_FIXTURES="${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  endif()
endforeach()

if(TARGET qwen3_guard_backbone_test)
  add_test(NAME qwen3_guard.backbone COMMAND qwen3_guard_backbone_test)
  set_tests_properties(qwen3_guard.backbone PROPERTIES
    LABELS "qwen3_guard;cpu;backbone")
endif()
if(TARGET qwen3_guard_prompt_test)
  # Rendered text always; token ids too when GUFO_QWEN3_GUARD_GEN_MODEL names
  # a model directory (its tokenizer.json).
  add_test(NAME qwen3_guard.prompt COMMAND qwen3_guard_prompt_test)
  set_tests_properties(qwen3_guard.prompt PROPERTIES
    LABELS "qwen3_guard;cpu;gen")
endif()
if(TARGET qwen3_guard_answer_test)
  add_test(NAME qwen3_guard.answer COMMAND qwen3_guard_answer_test)
  set_tests_properties(qwen3_guard.answer PROPERTIES
    LABELS "qwen3_guard;cpu;gen")
endif()
if(TARGET qwen3_guard_probe_test)
  add_test(NAME qwen3_guard.probe COMMAND qwen3_guard_probe_test)
  set_tests_properties(qwen3_guard.probe PROPERTIES
    LABELS "qwen3_guard;cpu;probe")
endif()
if(TARGET qwen3_guard_gen_parity_test)
  add_test(NAME qwen3_guard.gen_parity COMMAND qwen3_guard_gen_parity_test)
  set_tests_properties(qwen3_guard.gen_parity PROPERTIES
    LABELS "qwen3_guard;cpu;gen;quality;external-model"
    RESOURCE_LOCK qwen3_guard_model
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/qwen3_guard)
