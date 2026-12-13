# Qwen3Guard-Gen-0.6B and Qwen3Guard-Stream-0.6B as Gufo decision providers.
#
# Everything but gufo_qwen3_guard_hip (and its GPU test) builds without a GPU,
# and everything builds without an NPU. External extensions include only
# their own directory and Gufo's public <gufo/ext/...> headers, and link
# gufo_ext_runtime plus gufo::qwen_family (Gufo's Qwen tokenizer; an
# experimental header, see README "Gufo compatibility") and the C++ threads
# library; the hip target also links gufo_ext_hip and hip::host. The npu
# target uses <gufo/ext/experimental/npu.hpp>, whose gufo::npu symbols the
# gufo executable exports (modules resolve them there; the test executables
# link gufo_ext_core for them, as lfm3's do). No downloads, no processes.

if(NOT TARGET Threads::Threads)
  find_package(Threads REQUIRED)
endif()

# The Qwen3 dense backbone (config, safetensors reading, CPU backend, prefix
# cache, and the host-only planner of the hip backend, so CPU builds and tests
# have it). No guard types, so other Qwen3 models can reuse it.
gufo_extension_target(
  NAME gufo_qwen3_guard_backbone
  SOURCES
    src/backbone/backend.cpp
    src/backbone/config.cpp
    src/backbone/cpu_backbone.cpp
    src/backbone/prefix_cache.cpp
    src/backbone/tensor_file.cpp
    src/backbone/thread_pool.cpp
    src/backbone/weight_set.cpp
    src/backbone/hip/plan.cpp
    src/backbone/hipx/plan.cpp
    src/backbone/npu/npu_backbone.cpp
    src/backbone/npu/plan.cpp
    src/backbone/npu/q8_quant.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    Threads::Threads
)

# The npu backend's device half: gufo's Q8Gemm and BfpGemm programs on the
# XDNA NPU (src/backbone/npu/device_gemm.cpp, the only code that names
# gufo::npu). Built everywhere; it opens the NPU only after
# gufo::npu::ProbeDevices() finds one and --npu asks for it. Written and
# compiled; not yet run on an NPU.
gufo_extension_target(
  NAME gufo_qwen3_guard_npu
  SOURCES
    src/backbone/npu/device_gemm.cpp
  LINK_LIBRARIES
    gufo_qwen3_guard_backbone
    gufo_ext_runtime
    Threads::Threads
)

# Test-only: the npu backend's products emulated on the CPU in the NPU
# programs' number formats (Q8_0 one and two planes, bfp16ebs8), for the
# numerics and emulation tests. Uses gufo's bfp16ebs8 encoder, so it links
# gufo_ext_core (gufo_npu's host code).
gufo_extension_target(
  NAME gufo_qwen3_guard_npu_emulation
  SOURCES
    src/backbone/npu/emulated_gemm.cpp
  LINK_LIBRARIES
    gufo_qwen3_guard_backbone
    gufo_ext_core
    gufo_ext_runtime
    Threads::Threads
)
if(TARGET gufo_qwen3_guard_npu_emulation)
  # The integer dots vectorize; no fused multiply-add where gufo's host code
  # has none (the Q8 unpack and the bfp16 accumulation are float expressions).
  target_compile_options(gufo_qwen3_guard_npu_emulation PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3> $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()

# Host tier: registration entry, probes, tokenizer, the Gen prompt, labels,
# answer parser, request format and batch planner, the Stream head layout and
# the streaming re-tokenizer.
gufo_extension_target(
  NAME gufo_qwen3_guard
  SOURCES
    src/extension.cpp
    src/options.cpp
    src/probe.cpp
    src/tokenizer.cpp
    src/gen/batch.cpp
    src/gen/labels.cpp
    src/gen/parse.cpp
    src/gen/prompt.cpp
    src/gen/request.cpp
    src/stream/heads_config.cpp
    src/stream/retokenizer.cpp
  LINK_LIBRARIES
    gufo_qwen3_guard_backbone
    gufo_ext_runtime
    gufo::qwen_family
)

# Models and runners (no HIP: the CPU tests link this).
gufo_extension_target(
  NAME gufo_qwen3_guard_runtime
  SOURCES
    src/gen/model.cpp
    src/gen/moderation.cpp
    src/gen/runner.cpp
    src/chat/complete.cpp
    src/chat/prompt.cpp
    src/chat/provider.cpp
    src/chat/request.cpp
    src/stream/gpu_provider.cpp
    src/stream/heads.cpp
    src/stream/model.cpp
    src/stream/runner.cpp
    src/stream/session.cpp
    src/stream/session_json.cpp
  LINK_LIBRARIES
    gufo_qwen3_guard
    gufo_qwen3_guard_backbone
    gufo_ext_runtime
)

# The sized hip backend (src/backbone/hipx, every shape but 0.6B) is part of
# this target too; its host-only planner is in gufo_qwen3_guard_backbone.
# The hip backend of the backbone for Qwen3Guard-Gen: the engine and kernels
# of gufo's in-tree qwen3_reranker at 06aea4c2 (MIT; UPSTREAM.md), compiled for
# gfx1151. Only HIP builds have this target. Written and compiled; not yet run.
gufo_extension_target(
  NAME gufo_qwen3_guard_hip
  SOURCES
    src/backbone/hip/engine.cpp
    src/backbone/hip/hip_backbone.cpp
    src/backbone/hipx/engine.cpp
    src/backbone/hipx/hipx_backbone.cpp
  LINK_LIBRARIES
    gufo_qwen3_guard_backbone
    gufo_ext_runtime
    gufo_ext_hip
    hip::host
)
if(TARGET gufo_qwen3_guard_hip)
  gufo_extension_hip_sources(gufo_qwen3_guard_hip
    SOURCES src/backbone/hip/kernels.hip src/backbone/hipx/ops.hip)
  # kernels.hpp includes the host planner (plan.hpp, std::span).
  set_target_properties(gufo_qwen3_guard_hip PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
endif()

# Provider registration. In a HIP build it links the hip backend and passes
# its factory to the Gen runner (ENGINE_ENABLE_HIP, as pplx-decider's and
# lfm3's host targets do); a build or host without a usable GPU refuses to
# serve. Stream (0.2.0) is registered too and links the npu device half; it
# serves on the NPU only.
gufo_extension_target(
  NAME gufo_qwen3_guard_providers
  SOURCES
    src/provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_guard_runtime
    gufo_qwen3_guard_npu
    gufo_qwen3_guard
    gufo_qwen3_guard_backbone
    gufo_ext_runtime
)
if(TARGET gufo_qwen3_guard_providers AND TARGET gufo_qwen3_guard_hip)
  target_link_libraries(gufo_qwen3_guard_providers PRIVATE gufo_qwen3_guard_hip)
  target_compile_definitions(gufo_qwen3_guard_providers PRIVATE
    ENGINE_ENABLE_HIP=1)
endif()

foreach(target IN ITEMS gufo_qwen3_guard_backbone gufo_qwen3_guard
                        gufo_qwen3_guard_runtime gufo_qwen3_guard_hip
                        gufo_qwen3_guard_npu gufo_qwen3_guard_npu_emulation
                        gufo_qwen3_guard_providers)
  if(TARGET ${target})
    target_include_directories(${target} PUBLIC
      "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
  endif()
endforeach()

# Tests. All CPU but the two device tests, qwen3_guard.hip_gen (labels
# gpu;hip;gfx1151;device; HIP builds only; GPU lane) and
# qwen3_guard.npu_device (npu;xdna;device; NPU lane), docs/HARDWARE.md. Only
# the CPU tests carry `cpu`. The CPU lane runs -L cpu -LE 'gpu|hip|npu';
# -LE device also leaves out both device tests, while -LE gpu alone would
# still select npu_device. The parity tests need the model and its reference
# (GUFO_QWEN3_GUARD_GEN_MODEL and tests/fixtures/gen/reference.json;
# GUFO_QWEN3_GUARD_STREAM_MODEL and tests/fixtures/stream/reference.json) and
# skip with 77 without them. The re-tokenizer and session tests run on a
# synthetic checkpoint and a small tokenizer written by the test.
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
gufo_extension_target(
  NAME qwen3_guard_retokenizer_test
  SOURCES tests/retokenizer_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_stream_session_test
  SOURCES tests/stream_session_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_runtime Threads::Threads
)
gufo_extension_target(
  NAME qwen3_guard_stream_parity_test
  SOURCES tests/stream_parity_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_runtime
)

gufo_extension_target(
  NAME qwen3_guard_hip_plan_test
  SOURCES tests/hip_plan_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_backbone gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_hip_inputs_test
  SOURCES tests/hip_inputs_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_hip_gen_test
  SOURCES tests/hip_gen_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_hip gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_runtime gufo_ext_hip
                 hip::host
)
if(TARGET qwen3_guard_hip_gen_test)
  target_compile_definitions(qwen3_guard_hip_gen_test PRIVATE
    ENGINE_ENABLE_HIP=1)
endif()

# Sized models (4B, 8B): sharded weights, the size table and the probes (this
# package), the hipx planner, and the parity tests of the Gen, Stream and
# SafeRL providers (CPU backend, GUFO_QWEN3_GUARD_SIZED_GEN_MODEL,
# GUFO_QWEN3_GUARD_SIZED_STREAM_MODEL, GUFO_QWEN3_GUARD_SAFERL_MODEL; 77
# without them). The hipx_* device tests run on the GPU lane only.
gufo_extension_target(
  NAME qwen3_guard_sized_weights_test
  SOURCES tests/sized_weights_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_backbone gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_sized_probe_test
  SOURCES tests/sized_probe_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard gufo_qwen3_guard_backbone gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_hipx_plan_test
  SOURCES tests/hipx_plan_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_backbone gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_sized_gen_parity_test
  SOURCES tests/sized_gen_parity_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_sized_stream_parity_test
  SOURCES tests/sized_stream_parity_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_saferl_prompt_test
  SOURCES tests/saferl_prompt_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_saferl_parity_test
  SOURCES tests/saferl_parity_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_runtime
)
foreach(device_test IN ITEMS hipx_equiv hipx_gen hipx_stream hipx_saferl)
  gufo_extension_target(
    NAME qwen3_guard_${device_test}_test
    SOURCES tests/${device_test}_test.cpp
    LINK_LIBRARIES gufo_qwen3_guard_hip gufo_qwen3_guard_runtime
                   gufo_qwen3_guard gufo_qwen3_guard_backbone gufo_ext_runtime
                   gufo_ext_hip hip::host
  )
  if(TARGET qwen3_guard_${device_test}_test)
    target_compile_definitions(qwen3_guard_${device_test}_test PRIVATE
      ENGINE_ENABLE_HIP=1)
  endif()
endforeach()

# The npu backend's CPU tests (no NPU is opened by any of them).
gufo_extension_target(
  NAME qwen3_guard_npu_plan_test
  SOURCES tests/npu_plan_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_backbone gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_npu_backbone_test
  SOURCES tests/npu_backbone_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_npu_emulation gufo_qwen3_guard_backbone
                 gufo_ext_core gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_npu_runner_test
  SOURCES tests/npu_runner_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_npu gufo_qwen3_guard_npu_emulation
                 gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_core gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_npu_emulation_test
  SOURCES tests/npu_emulation_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_npu_emulation gufo_qwen3_guard_runtime
                 gufo_qwen3_guard gufo_qwen3_guard_backbone gufo_ext_core
                 gufo_ext_runtime
)
gufo_extension_target(
  NAME qwen3_guard_npu_device_test
  SOURCES tests/npu_device_test.cpp
  LINK_LIBRARIES gufo_qwen3_guard_npu gufo_qwen3_guard_npu_emulation
                 gufo_qwen3_guard_runtime gufo_qwen3_guard
                 gufo_qwen3_guard_backbone gufo_ext_core gufo_ext_runtime
)

foreach(test IN ITEMS qwen3_guard_sized_gen_parity_test
                      qwen3_guard_sized_stream_parity_test
                      qwen3_guard_saferl_prompt_test
                      qwen3_guard_saferl_parity_test
                      qwen3_guard_hipx_equiv_test qwen3_guard_hipx_gen_test
                      qwen3_guard_hipx_stream_test qwen3_guard_hipx_saferl_test
                      qwen3_guard_prompt_test qwen3_guard_gen_parity_test
                      qwen3_guard_answer_test qwen3_guard_retokenizer_test
                      qwen3_guard_stream_parity_test qwen3_guard_hip_inputs_test
                      qwen3_guard_hip_gen_test qwen3_guard_npu_emulation_test
                      qwen3_guard_npu_device_test)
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
if(TARGET qwen3_guard_retokenizer_test)
  # The small tokenizer always; the Qwen3 tokenizer too when
  # GUFO_QWEN3_GUARD_STREAM_MODEL names the model directory.
  add_test(NAME qwen3_guard.retokenizer COMMAND qwen3_guard_retokenizer_test)
  set_tests_properties(qwen3_guard.retokenizer PROPERTIES
    LABELS "qwen3_guard;cpu;stream")
endif()
if(TARGET qwen3_guard_stream_session_test)
  add_test(NAME qwen3_guard.stream_session
    COMMAND qwen3_guard_stream_session_test)
  set_tests_properties(qwen3_guard.stream_session PROPERTIES
    LABELS "qwen3_guard;cpu;stream;robustness")
endif()
if(TARGET qwen3_guard_stream_parity_test)
  # Also writes its gate numbers to stream_parity_report.json in the test's
  # build directory.
  add_test(NAME qwen3_guard.stream_parity
    COMMAND qwen3_guard_stream_parity_test --out stream_parity_report.json)
  set_tests_properties(qwen3_guard.stream_parity PROPERTIES
    LABELS "qwen3_guard;cpu;stream;quality;external-model"
    RESOURCE_LOCK qwen3_guard_model
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
endif()

if(TARGET qwen3_guard_hip_plan_test)
  # The hip backend's host planner (weights, boundary, micro-batches, packed
  # layout, device bytes) against the donor's rules; no model, no GPU. Its
  # labels avoid "hip" so the CPU lane (-LE 'gpu|hip|npu') runs it.
  add_test(NAME qwen3_guard.hip_plan COMMAND qwen3_guard_hip_plan_test)
  set_tests_properties(qwen3_guard.hip_plan PROPERTIES
    LABELS "qwen3_guard;cpu;gen;plan")
endif()
if(TARGET qwen3_guard_hip_inputs_test)
  # The hip path's inputs (prompt, ids, label tokens, preambles, groups) are
  # the CPU backend's, and the re-prefill path gives Classify's verdicts bit
  # for bit on the CPU backend. Needs GUFO_QWEN3_GUARD_GEN_MODEL; 77 without.
  add_test(NAME qwen3_guard.hip_inputs COMMAND qwen3_guard_hip_inputs_test)
  set_tests_properties(qwen3_guard.hip_inputs PROPERTIES
    LABELS "qwen3_guard;cpu;gen;quality;external-model"
    RESOURCE_LOCK qwen3_guard_model
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
endif()
if(TARGET qwen3_guard_hip_gen_test)
  # GPU lane only (docs/HARDWARE.md): HIP label probabilities against the CPU
  # backend and the transformers reference, and the engine's exactness
  # guarantees. 77 without GUFO_QWEN3_GUARD_GEN_MODEL or a gfx1151 device.
  add_test(NAME qwen3_guard.hip_gen
    COMMAND qwen3_guard_hip_gen_test --out hip_gen_report.json)
  set_tests_properties(qwen3_guard.hip_gen PROPERTIES
    LABELS "qwen3_guard;gpu;hip;gfx1151;device;gen;quality;external-model"
    RESOURCE_LOCK qwen3_guard_model
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
endif()

# Sized models. Names and labels fixed by the plan (docs/sizes); model-dependent
# tests skip with 77.
if(TARGET qwen3_guard_sized_weights_test)
  add_test(NAME qwen3_guard.sized_weights COMMAND qwen3_guard_sized_weights_test)
  set_tests_properties(qwen3_guard.sized_weights PROPERTIES
    LABELS "qwen3_guard;cpu;sizes;backbone")
endif()
if(TARGET qwen3_guard_sized_probe_test)
  # Synthetic directories always; the real checkpoints under
  # GUFO_QWEN3_GUARD_LIBRARY (default /mnt/library/weights) when present.
  add_test(NAME qwen3_guard.sized_probe COMMAND qwen3_guard_sized_probe_test)
  set_tests_properties(qwen3_guard.sized_probe PROPERTIES
    LABELS "qwen3_guard;cpu;sizes;probe")
endif()
if(TARGET qwen3_guard_hipx_plan_test)
  add_test(NAME qwen3_guard.hipx_plan COMMAND qwen3_guard_hipx_plan_test)
  set_tests_properties(qwen3_guard.hipx_plan PROPERTIES
    LABELS "qwen3_guard;cpu;sizes;plan"
    SKIP_RETURN_CODE 77)
endif()
# The CPU suite runs the 4B parity tests on the plan's CPU subsets (12 Gen
# conversations, 6 Stream conversations, 4 SafeRL prompts: a 4B forward on
# the CPU backend takes seconds); run a binary without --limit for its whole
# fixture. The GPU tests below always run the whole fixture.
set(qwen3_guard_sized_gen_parity_args --limit 12)
set(qwen3_guard_sized_stream_parity_args --limit 6)
set(qwen3_guard_saferl_prompt_args)
set(qwen3_guard_saferl_parity_args --limit 4)
foreach(sized IN ITEMS sized_gen_parity sized_stream_parity saferl_prompt
                       saferl_parity)
  if(TARGET qwen3_guard_${sized}_test)
    add_test(NAME qwen3_guard.${sized}
      COMMAND qwen3_guard_${sized}_test ${qwen3_guard_${sized}_args})
    set_tests_properties(qwen3_guard.${sized} PROPERTIES
      LABELS "qwen3_guard;cpu;sizes;quality;external-model"
      RESOURCE_LOCK qwen3_guard_model
      SKIP_RETURN_CODE 77
      TIMEOUT 3600)
  endif()
endforeach()
foreach(sized IN ITEMS hipx_equiv hipx_gen hipx_stream hipx_saferl)
  if(TARGET qwen3_guard_${sized}_test)
    add_test(NAME qwen3_guard.${sized}
      COMMAND qwen3_guard_${sized}_test --out ${sized}_report.json)
    set_tests_properties(qwen3_guard.${sized} PROPERTIES
      LABELS "qwen3_guard;gpu;hip;gfx1151;device;sizes;quality;external-model"
      RESOURCE_LOCK qwen3_guard_model
      SKIP_RETURN_CODE 77
      TIMEOUT 3600)
  endif()
endforeach()

# The npu backend. Every test here but qwen3_guard.npu_device is a CPU test
# whose labels avoid "npu", so the CPU lane (-LE 'gpu|hip|npu') runs it; none
# opens an NPU.
if(TARGET qwen3_guard_npu_plan_test)
  # Arena bytes, dispatch counts, K/V and pinned bytes of the npu backend for
  # Qwen3-0.6B against the Q8Gemm/BfpGemm limits; with
  # GUFO_QWEN3_GUARD_STREAM_MODEL also checked against the checkpoint's
  # config and safetensors header. Writes npu_plan_report.json.
  add_test(NAME qwen3_guard.npu_plan
    COMMAND qwen3_guard_npu_plan_test --out npu_plan_report.json)
  set_tests_properties(qwen3_guard.npu_plan PROPERTIES
    LABELS "qwen3_guard;cpu;stream;plan")
endif()
if(TARGET qwen3_guard_npu_backbone_test)
  # Synthetic model: with an exact FP32 Gemm the npu backbone gives the CPU
  # backend's bits; the emulated formats against exact products and their
  # own definitions; split and thread invariance; RoPE pairing and angles.
  add_test(NAME qwen3_guard.npu_backbone COMMAND qwen3_guard_npu_backbone_test)
  set_tests_properties(qwen3_guard.npu_backbone PROPERTIES
    LABELS "qwen3_guard;cpu;stream;backbone;emulation")
endif()
if(TARGET qwen3_guard_npu_runner_test)
  # The Stream runner as the provider builds it: without --npu it serves on
  # the CPU; with --npu and no NPU it fails with a clear message (skipped
  # when an NPU is present, so this test never opens one).
  add_test(NAME qwen3_guard.npu_runner COMMAND qwen3_guard_npu_runner_test)
  set_tests_properties(qwen3_guard.npu_runner PROPERTIES
    LABELS "qwen3_guard;cpu;stream;robustness")
endif()
if(TARGET qwen3_guard_npu_emulation_test)
  # Gate 4 on the emulation: the 60 stream conversations through the npu
  # backend with emulated products in the default formats, against the CPU
  # backend. Needs GUFO_QWEN3_GUARD_STREAM_MODEL; 77 without. The four-format
  # table: --config all (docs/QUALITY.md).
  add_test(NAME qwen3_guard.npu_emulation
    COMMAND qwen3_guard_npu_emulation_test --config default
            --out npu_emulation_report.json)
  set_tests_properties(qwen3_guard.npu_emulation PROPERTIES
    LABELS "qwen3_guard;cpu;stream;quality;external-model;emulation"
    RESOURCE_LOCK qwen3_guard_model
    SKIP_RETURN_CODE 77
    TIMEOUT 7200)
endif()
if(TARGET qwen3_guard_npu_device_test)
  # NPU lane only (docs/HARDWARE.md): one-layer numerics and stream parity on
  # the device against the CPU backend and the emulation, push and user-turn
  # latency. 77 without an NPU or GUFO_QWEN3_GUARD_STREAM_MODEL. Never run
  # yet.
  add_test(NAME qwen3_guard.npu_device
    COMMAND qwen3_guard_npu_device_test --out npu_device_report.json)
  set_tests_properties(qwen3_guard.npu_device PROPERTIES
    LABELS "qwen3_guard;npu;xdna;device;stream;quality;external-model"
    RESOURCE_LOCK qwen3_guard_model
    SKIP_RETURN_CODE 77
    TIMEOUT 7200)
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/qwen3_guard)
install(DIRECTORY "${GUFO_EXTENSION_BUILD_ROOT}/LICENSES/"
  DESTINATION share/licenses/gufo/extensions/qwen3_guard/third-party)
