Welcome to the KernelMax wiki!
# KernelMax Project Context

## What KernelMax is

KernelMax is an early-stage inference-systems research project focused on making local mixture-of-experts (MoE) language-model inference faster on Apple Silicon using MLX, MLX-LM, and eventually custom Metal kernels.

The project is not simply “an AI writes faster kernels.” Its main purpose is to build a trustworthy auto-research loop that:

1. Measures an unchanged local-MoE baseline.
2. Profiles the workload to find a real bottleneck.
3. Proposes one isolated optimization.
4. Implements that optimization as a candidate.
5. Verifies that the candidate remains correct.
6. Benchmarks it against the unchanged baseline.
7. Accepts, rejects, or marks the result inconclusive.
8. Records the evidence and uses it to choose the next experiment.

The project is still being built. Goals, thresholds, planned files, and architecture descriptions must not be presented as completed or measured results.

## Main research goal

Our primary goal is:

> Produce a reproducible 10% end-to-end batch-one decode improvement on one real quantized MoE workload running locally on a fixed Apple-Silicon machine.

Our stretch goal is a 15% improvement.

For an individual candidate, a proposed acceptance threshold is at least a 5% median improvement above measured benchmark noise, provided that:

- Correctness passes.
- Model quality remains within the allowed tolerance.
- Memory use remains acceptable.
- The improvement appears in end-to-end inference, not only in an isolated microbenchmark.
- The result survives repeated controlled A/B trials.

These numbers are targets, not current results.

A well-documented negative result is still valuable. If an optimization fails, we should preserve why it failed so another agent does not repeat the same experiment.

## Initial scope

The first version should stay deliberately narrow:

- One Apple-Silicon machine
- One quantized MoE model
- One pinned model and tokenizer revision
- One fixed benchmark workload
- MLX or MLX-LM as the unchanged reference implementation
- Batch-one local inference
- Prefill and decode measured separately
- One optimization candidate at a time
- Correctness, latency, throughput, memory, and thermal measurements

We would like the project to support a useful MoE workload on a 16 GB Mac, but the actual model must be selected through memory-fit testing. A model’s checkpoint size is not its full runtime requirement because KV cache, activations, temporary buffers, libraries, and weight unpacking also consume memory.

CUDA, Triton, PyTorch, vLLM, and cloud-GPU optimization are separate backend tracks. They can share experimental formats, but they require separate baselines and cannot inherit Apple-Silicon results.

## How the system works

```text
Unmodified local-MoE baseline
              ↓
        Workload profiler
              ↓
     Measured bottleneck
              ↓
          Orchestrator
    chooses one hypothesis
              ↓
       Candidate package
              ↓
     Compile and load checks
              ↓
       Correctness evaluator
          PASS / FAIL
              ↓
      Controlled A/B benchmark
              ↓
ACCEPT / REJECT / INCONCLUSIVE
              ↓
    Append-only experiment journal
              ↓
       Next experiment
```

## Component responsibilities

### Target

The target layer owns:

- The pinned model and tokenizer
- Reference MoE execution
- Prompt and generation workloads
- Model loading
- The stable interface candidates must implement

The reference implementation should remain unchanged during candidate comparisons.

### Orchestrator

The orchestrator controls the research process. It may:

- Read previous experiment reports
- Analyze profiling data
- Choose the next hypothesis
- Manage experiment budgets
- Create candidate packages
- Request evaluations
- Interpret evaluator feedback

The orchestrator cannot:

- Change correctness tolerances
- Modify benchmark prompts
- alter the timing procedure
- Rewrite reference outputs
- Change acceptance thresholds
- Approve its own candidate

The orchestrator coordinates the research loop; it is not the judge.

### Candidate

A candidate represents one isolated, testable optimization. Examples include:

- Removing an unnecessary tensor copy
- Eliminating an MLX graph break
- Fusing compatible operations
- Improving expert-token grouping
- Specializing execution for measured shapes
- Changing a tensor layout
- Implementing one custom Metal operation

A candidate should not rewrite the entire model. Narrow changes make it possible to determine what caused a performance difference.

A future candidate bundle may resemble:

```text
candidates/<candidate-id>/
├── manifest.json
├── implementation.py or kernel.metal
├── wrapper.py
└── build_config.json
```

The manifest should explain:

- The hypothesis
- The component being changed
- The expected performance benefit
- Supported shapes and data types
- Known risks
- The parent experiment
- Required build or runtime features

### Evaluator

The evaluator is protected from optimization agents. It independently determines whether a candidate succeeds.

It owns:

- Reference outputs
- Correctness tolerances
- Held-out test inputs
- Benchmark timing
- Accelerator synchronization
- Warmup policy
- Trial count
- Memory limits
- Statistical analysis
- Final verdicts

Its three possible verdicts are:

- `ACCEPT`: correct and reliably faster
- `REJECT`: incorrect, slower, unstable, or outside resource limits
- `INCONCLUSIVE`: the apparent difference is too close to noise or the experiment was confounded

A fast but incorrect candidate must always be rejected.

### Reports and journal

Every experiment should produce a reviewable report containing:

- Exact hardware
- macOS and software versions
- Model and tokenizer revisions
- Workload configuration
- Candidate hash
- Correctness result
- Maximum numerical error
- Raw benchmark trials
- Median and variation
- Prefill or time-to-first-token measurements
- Decode latency or tokens per second
- Peak memory
- Thermal and power context when available
- Final verdict and explanation

Rejected experiments should remain in the journal. The search history must not be edited to make the system appear more successful.

## Correctness requirements

Correctness is checked before performance.

Tests should eventually include:

- Held-out prompts
- Very short and long inputs
- Uneven or non-divisible tensor shapes
- Skewed expert routing
- Empty-expert cases
- Undersized final batches
- Numerically extreme but valid inputs
- Fixed tolerances appropriate to the operation and data type

Reduced precision is allowed only behind explicit numerical and model-quality gates.

## Benchmark requirements

A fair comparison must use:

- The same model weights
- The same quantization
- The same tokenizer
- The same prompts
- The same generation settings
- The same output length
- The same machine
- Similar starting thermal conditions
- Proper synchronization around accelerator work
- Warmup followed by repeated interleaved baseline/candidate trials

A single fastest run is not evidence. The candidate must beat the baseline consistently by more than the system’s measured noise.

Operator-level improvements are useful for diagnosis, but the main project goal is an end-to-end inference improvement.

## Implementation order

Agents should build KernelMax in this order:

1. Pin the environment and workload.
2. Establish the unchanged MLX/MLX-LM baseline.
3. Measure normal benchmark noise.
4. Implement the correctness evaluator.
5. Implement the controlled A/B benchmark runner.
6. Define and enforce the candidate contract.
7. Run one manually created candidate through the entire system.
8. Verify that reports and journal entries are reproducible.
9. Add the orchestrator after the deterministic loop works.
10. Attempt unattended multi-experiment research only after the evaluator is trusted.

Optimization work should follow this ladder:

1. MLX compilation, fusion, graph-break removal, and unnecessary-copy elimination
2. Measured-shape specialization and dispatch
3. Expert routing, grouping, or batching improvements
4. Custom Metal kernels only when profiling justifies them

## Current priorities

The immediate priorities are:

1. Choose a quantized MoE workload that fits the target Mac with safe memory headroom.
2. Establish a reproducible baseline.
3. Create a protected correctness and performance evaluator.
4. Define the candidate interface.
5. Demonstrate one complete manual experiment.
6. Only then connect an agentic orchestrator.

The Sol-orchestrated adaptive thermal, power, and precision policy is currently on hold. Agents should not implement it unless the project owner explicitly reactivates it.

## Non-goals for the first milestone

Do not expand the project into:

- A universal optimizer for every model
- Multiple models or hardware backends at once
- A dashboard before the evaluator works
- An unnecessarily complicated multi-agent system
- Automatic runtime precision switching
- An LLM request during timed token generation
- A result based only on a microbenchmark
- A reproduction of another project’s CUDA speedup

Results from FlipFloppers or other CUDA projects are references only. They are not KernelMax results.

## Truthful way to describe the project

Until the full loop and real measurements exist, describe KernelMax as:

> An early Apple-Silicon MLX/Metal MoE inference project building reproducible baselines, evaluator-controlled correctness gates, and an agent-guided optimization loop.

Do not claim that KernelMax already:

- Beats MLX or MLX-LM
- Achieved the 10% or 15% target
- Autonomously discovers optimized kernels
- Supports a particular large model on 16 GB
- Produced accepted Metal kernels
- Reproduced CUDA results from another system

Every progress report should clearly distinguish among:

- Implemented code
- Passing tests
- Measured results
- Proposed architecture
- Performance targets
- Unverified hypotheses

## Instructions for agents starting work

Before changing anything:

1. Inspect the live repository tree, current branch, Git status, and recent commits.
2. Do not assume that a file shown in a proposed directory tree exists.
3. Identify whether the task belongs to the target, evaluator, orchestrator, candidate, tests, or documentation.
4. Preserve unrelated user changes.
5. Do not invent commands, benchmarks, or results.
6. Run the narrowest relevant validation first.
7. Report exactly what changed and what was tested.
8. State whether any performance number is measured, targeted, or theoretical.
9. Never weaken the evaluator to make a candidate pass.
10. Ask for human direction before materially changing the locked experimental contract.