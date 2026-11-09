# FIDESlib AMD 2.2.0

A server-side CKKS GPU library fully interoperable with OpenFHE, ported to AMD GPUs with HIP/ROCm.

This is the AMD port of FIDESlib. It tracks the upstream CUDA
implementation and replaces the CUDA runtime with HIP, NCCL with RCCL, and NVTX with roctx.

## Improvements in version 2.2.0

- **CPU/GPU bit-compatibility**: every GPU operation is bit-identical to the patched-OpenFHE
  CPU reference (verified with exact ciphertext comparison).
- **SlotsToCoeffs-first and iterative bootstrapping** (`EvalBootstrapStCFirst`, `numIterations`).
- **Complex-valued CKKS** encoding via `SetCKKSDataType(COMPLEX)`.
- **Sparse plaintext compression**: plaintexts with fewer than the maximum slots are stored
  compressed on the GPU (only the used slots per limb), cutting VRAM for bootstrap
  precomputation matrices and large constants.
- **Server→client return path**: `UnloadCiphertext` plus ciphertext serialization.
- **OpenFHE 1.6.1 compatibility** with selectable patched-install modes and a non-FMA codegen guard.
- Portable 1D NTT/INTT kernels and other performance work.
- A local coverage pipeline and a static kernel-usage report.
- Closes issues **#11, #15, #29, #32, #33, #42**; supersedes pull requests **#18, #45**.

See [CHANGES.md](CHANGES.md) for the full changelog (added features, fixed issues and
superseded pull requests).

## Features

- Full CKKS implementation: Add, AddPt, AddScalar, Mult, MultPt, MultScalar, Square, Rotate, RotateHoisted, Bootstrap.
- OpenFHE interoperability for FIXEDMANUAL, FIXEDAUTO, FLEXIBLEAUTO and FLEXIBLEAUTOEXT.
- Hardware acceleration with AMD ROCm via HIP.
- High-performance NTT/INTT implementation.
- Hybrid Key-Switching.
- Multi-GPU support with RCCL.
- Sparse Secret Encapsulation support (bootstrapping on one GPU).
- Many performance optimizations.

## Supported parameters

FIDESlib implements the CKKS-RNS scheme and interoperates **bit-exactly** with the patched
OpenFHE 1.6.1 for the following choices:

- **Scaling techniques**: `FIXEDMANUAL`, `FIXEDAUTO`, `FLEXIBLEAUTO`, `FLEXIBLEAUTOEXT`.
- **Secret-key distributions**: `UNIFORM_TERNARY`, `SPARSE_TERNARY`, `SPARSE_ENCAPSULATED`.
- **CKKS data types**: `REAL`, `COMPLEX` (`CCParams::SetCKKSDataType`).
- **Key-switching technique**: `HYBRID`, with configurable digit size and number of large digits.
- **Bootstrapping**: ModRaise-first (standard), SlotsToCoeffs-first (`EvalBootstrapStCFirst`) and
  iterative (`numIterations`); dense and sparse packing; level budgets such as `{5,4}`, `{3,3}` or
  `{1,1}`; FLEXIBLEAUTO, FLEXIBLEAUTOEXT, FIXEDAUTO and FIXEDMANUAL.
- **Operations** (immutable, in-place and `*Mutable` forms where applicable): Add, Sub, Negate,
  AddScalar / AddPt, Mult, MultScalar / MultPt, Square, Rotate, RotateHoisted, FastRotation and its
  extended-basis variant, Chebyshev series, AddMany, Accumulate / Broadcast, Rescale, SetLevel,
  Bootstrap.
- **Key / context serialization**: eval-mult and automorphism keys, public/private/context
  round-trips, and ciphertext unload + (de)serialization for the server→client path.
- **GPU targets**: AMD GPUs supported by ROCm. The default architecture is `gfx942` (MI300 series);
  set `FIDESLIB_ARCH` for anything else.
- **Multi-GPU** via RCCL, peer access or peer copies; see the limitations below.

## Differences from FIDESlib 2.2.0

- The CUDA runtime is replaced with HIP, NCCL with RCCL, and NVTX with roctx. NVTX lifetime and memory-pool
  ranges are not available.
- The 128-bit accumulators are reduced with the native modulo instead of the Shoup reduction of 2.2.0, so key
  switching is slower than in 2.2.0. Results are the same.
- See [CHANGES.md](CHANGES.md) for the fixes to 2.2.0 included here.

## Known limitations

- `SPARSE_ENCAPSULATED` bootstrapping runs on one GPU only; on several GPUs it fails with a clear error.
- Plaintext compression is used on one GPU only; on several GPUs plaintexts stay at full size.
- Multi-GPU has been tested on 2 GPUs, in the three modes (RCCL, peer access, peer copies).
- The coverage scripts and `scripts/kernel_usage.py` come from 2.2.0 and have not been run on HIP. `COVERAGE.md`,
  `KERNEL_USAGE.md` and `BITCOMPAT.md` are 2.2.0's records, measured on CUDA.

## Compilation

> [!IMPORTANT]
> Requirements:
>  - AMD ROCm, including HIP and the roctx tracing library (`libroctx64.so`). Developed and tested against ROCm 10.1.
>  - The Clang of the ROCm installation, first in `PATH` (`/opt/rocm/llvm/bin`), for host code; `amdclang++` from ROCm
>    for device code. A system Clang does not find the ROCm device library.
>  - CMake version 3.25.2 or greater.
>  - A GPU supported by your ROCm installation. The default target architecture is `gfx942` (MI300 series);
>    set `FIDESLIB_ARCH` for anything else.
>  - (Optional) RCCL, the ROCm Communication Collectives Library, to enable Multi-GPU support.

### Requirements installation

For the ROCm software stack, follow the official AMD installation guides. For the remaining
dependencies, install them using the package manager or method of your choice.

On Ubuntu:

```bash
apt install make build-essential cmake git clang libomp-dev
```

> [!NOTE]
> CMake package on Ubuntu may be older than expected; install it using snap, pip or build from source.

> [!NOTE]
> RCCL and roctx ship with a standard ROCm installation. If RCCL is not found the project still builds, but
> Multi-GPU support is disabled.

### FIDESlib compilation

In order to be able to compile the project, one must follow these steps:

- Clone this repository.
- Generate the Makefile with CMake.
- Build the project.

```bash
export PATH=/opt/rocm/llvm/bin:$PATH

# First build: installs the patched OpenFHE 1.6.1, then builds FIDESlib.
cmake -S . -B build -DFIDESLIB_INSTALL_OPENFHE=ON
cmake --build build -j

# Subsequent builds (the patched OpenFHE is already installed):
cmake -S . -B build -DFIDESLIB_INSTALL_OPENFHE=OFF
cmake --build build -j
```

`FIDESLIB_ARCH` selects the target architecture, `gfx942` by default.

FIDESlib needs a **patched OpenFHE 1.6.1** in order to access some internals needed for
bit-exact interoperability. This patched version can be installed automatically by setting
`FIDESLIB_INSTALL_OPENFHE=ON` (default `OFF`); once installed, the flag can be turned off on
subsequent FIDESlib builds. The patched install builds OpenFHE's **static** libraries, which
FIDESlib links against.

Three ways of obtaining the reference are available (via `FIDESLIB_OPENFHE_SOURCE`):

| Mode                       | Source                                                                 | Use when |
|----------------------------|------------------------------------------------------------------------|----------|
| `patch` *(default)*        | Official OpenFHE `v1.6.1` + `deps/fideslib-1.6.1-compile.patch`         | Normal builds; the full bit-exact reference. |
| `patch-minimal`            | Official OpenFHE `v1.6.1` + `deps/fideslib-1.6.1-compile-minimal.patch` | You only need the compile/API surface (drops the bit-exact reference changes). |
| `port`                     | The fully modified `1.6.1-fideslib` fork branch                         | You want the upstream-ready fork instead of the patch. |

The installer is `deps/build.sh <install-prefix>` and can also be run directly. If you already
have a patched OpenFHE 1.6.1, point `OPENFHE_INSTALL_PREFIX` at it and set
`FIDESLIB_INSTALL_OPENFHE=OFF`.

> [!WARNING]
> FIDESlib reproduces OpenFHE's Chebyshev / functional-bootstrapping arithmetic bit-for-bit,
> which requires identical (**non-FMA**) floating-point codegen on both sides. CMake warns if
> the found OpenFHE was built with FMA-enabling flags, and a runtime probe throws unless
> `FIDESLIB_ALLOW_OPENFHE_FMA=1` is set. Build OpenFHE with `-DWITH_NATIVEOPT=OFF`.

The patch is applied by `deps/build.sh`, which checks out the `fideslib-ref-v1.5.1.1` tag of OpenFHE and applies
`deps/fideslib-ref-1.5.1.1-amd.patch`. That patch is the upstream `deps/fideslib-ref-1.5.1.1.patch` with the OpenFHE
host compiler switched from GCC to Clang, so that OpenFHE and FIDESlib are built with the same toolchain.

The build process produces the following artifacts:

- fideslib.a: The FIDESlib static library to be linked to any client application.
- fideslib-test: The test suite executable if selected.
- fideslib-bench: The benchmark suite executable if selected.
- gpu-test: A dummy executable to search for the HIP capable devices on the machine.
- dummy: Another dummy executable.

The following options can be used with CMake to configure the build. The default value for each option is denoted in
**boldface** under the **Values** column:

| CMake Option                  | Values                                                 | Description                                                                                                            |
|-------------------------------|--------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------|
| `FIDESLIB_ARCH`               | **"gfx942"**,string                                    | Select the GPU architectures of the selected backend. Accepts any `CMAKE_HIP_ARCHITECTURES` value, e.g. `gfx90a`.      |
| `ROCM_PATH`                   | **"/opt/rocm"**,string                                 | Path to the ROCm installation used for HIP, RCCL and roctx. Relative paths are resolved from the project root directory. |
| `CMAKE_BUILD_TYPE`            | **"Release"**, "Debug", "MinSizeRel", "RelWithDebInfo" | Select the compilation build type.                                                                                     |
| `FIDESLIB_INSTALL_PREFIX`     | **"/usr/local"**,string                                | Select prefix path for the installation path of FIDESlib. Relative paths are resolved from the project root directory. |
| `OPENFHE_INSTALL_PREFIX`      | **"/usr/local"**,string                                | Select prefix path for the installation path of OpenFHE. Relative paths are resolved from the project root directory.  |
| `FIDESLIB_INSTALL_OPENFHE`    | ON / **OFF**                                           | Enable the automatic installation of the patched OpenFHE 1.6.1. Needed the first time.                          |
| `FIDESLIB_OPENFHE_SOURCE`     | **"patch"**, "patch-minimal", "port"                  | How the auto-installer obtains OpenFHE (see the table above).                                                          |
| `FIDESLIB_COMPILE_TESTS`      | **ON** / OFF                                           | Build the tests for verifying the functionality of the project.                                                        |
| `FIDESLIB_COMPILE_BENCHMARKS` | **ON** / OFF                                           | Build the benchmarks executable.                                                                                       |
| `FIDESLIB_ENABLE_COVERAGE`    | ON / **OFF**                                           | Build with gcov host-side coverage instrumentation (`scripts/run_coverage.sh`).                                        |
| `BUILD_STATIC`                | **ON** / OFF                                           | Also build static versions of the FIDESlib library.                                                                    |

A typical first build, installing the patched OpenFHE alongside the library into a local prefix, looks like this:

```bash
cmake -S . -B build \
  -DFIDESLIB_INSTALL_OPENFHE=ON \
  -DOPENFHE_INSTALL_PREFIX=deps/openfhe-install \
  -DFIDESLIB_ARCH=gfx942
cmake --build build -j
```

> [!IMPORTANT]
> With `FIDESLIB_INSTALL_OPENFHE=ON`, CMake invokes `deps/build.sh` using a working directory relative to the build
> directory, so the build directory must be a direct child of the project root (`-B build` works, `-B /tmp/build`
> does not). Note also that `build.sh` starts by deleting `deps/openfhe-src` and re-cloning the submodule.

> [!NOTE]
> The test and benchmark suites fetch GoogleTest and Google Benchmark at configure time, so the first configuration
> needs network access. Set `FIDESLIB_COMPILE_TESTS=OFF` and `FIDESLIB_COMPILE_BENCHMARKS=OFF` to skip them.

### FIDESlib Installation

Installing the library is as easy as running the following command:

```bash
cmake --build $PATH_TO_BUILD_DIR --target install -j
```

FIDESlib is currently ready to be consumed as a CMake library. The template project on the examples directory shows how
to build and run a FIDESlib client application and contains examples of usage of most of the functionality provided by
FIDESlib.

> [!NOTE]
> As the default installation prefix for FIDESlib is /usr/local you may need administrator privileges. Change this
> using the previously mentioned configuration options.

## Usage

Check examples for projects that use FIDESlib.

## Coverage

The repository ships a local coverage pipeline (`scripts/run_coverage.sh`) that measures how much of the
library is executed while the test suite runs. Current figures and what they do/do not include are
tracked in [COVERAGE.md](COVERAGE.md).

Requirements:

- A working ROCm environment (the tests need a GPU).
- `gcovr`: `pip3 install gcovr`
- `codecov-cli` (only to upload reports to Codecov): `pip3 install codecov-cli`

Run the pipeline (configures a `build-coverage/` directory, builds the tests, runs them and generates
HTML + Cobertura reports under `coverage/`):

```bash
./scripts/run_coverage.sh
```

The suite is large; a single long process may exceed per-job memory/time limits
(and one crashing test aborts the whole measurement). An alternative sharded
driver, `scripts/run_coverage_sharded.sh`, launches **each test case in its own
process**, accumulates gcov counters across all of them, is crash-isolated and
resumable, and records per-case RSS under `coverage/.stats/`:

```bash
./scripts/run_coverage_sharded.sh
# limit or resume with a subset:
TEST_FILTER='OpenFHEInterfaceTests*:OpenFHEBootstrapTests*' ./scripts/run_coverage_sharded.sh
```

To fail the run when line coverage is below a target, or to upload the report to Codecov:

```bash
COVERAGE_MIN_LINE=60 ./scripts/run_coverage.sh
CODECOV_TOKEN=<upload token> ./scripts/run_coverage.sh
```

Additional environment variables (all optional): `FIDESLIB_ARCH` (target architecture), `OPENFHE_INSTALL_PREFIX` (non-default OpenFHE
install), `BUILD_DIR` (default `build-coverage`), `REPORT_DIR` (default `coverage`), `JOBS`,
`TEST_FILTER` (gtest filter, e.g. `NTTTests/NTTTest.*` or `:AccumulateBroadcast.*`; empty = the whole suite).

Coverage is collected with gcov (`--coverage`, enabled through the `FIDESLIB_ENABLE_COVERAGE` CMake
option) and reported with gcovr. Only `src/` and `api/` are measured; tests, benchmarks and
third-party code are excluded.

> [!WARNING]
> gcov instruments the **host** side of `.cpp`/`.cu` files. **Device** code
> (`__device__`/`__global__` bodies) is not instrumented and will show up as uncovered, so
> kernel-heavy files report low percentages even when they are well tested. Treat the numbers as
> host-code coverage.

## Docker

> [!WARNING]
> The Dockerfile in the docker directory has not been ported yet: it still builds on an NVIDIA CUDA base image and
> will not work for this AMD port. Build natively against a ROCm installation instead.
