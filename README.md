# Patches for llama.cpp on AIX

Unofficial patches that make [llama.cpp](https://github.com/ggml-org/llama.cpp) build and run on AIX (64-bit, big endian), and that use the Matrix-Multiply Assist (MMA) instructions of POWER10 and later for more tensor types and operations.

This is part of a personal project to port modern software to AIX, using AI. The full list is at [porting-to-aix-with-ai](https://github.com/okajimamas/porting-to-aix-with-ai).

- Base: llama.cpp `b3c478156041f545dc4f36a036e1a283ccac62b2`

There is no warranty and no support. This repository is not affiliated with or endorsed by IBM or the llama.cpp project.

## Why this exists

I like AIX, and it made me sad that there is not a single supported web browser for it. So I decided to see modern software running on AIX, using AI.

This is an experimental project, not a polished or production-ready port, and it has only been tested lightly. If you use AIX, I hope it saves you some time.

## Credits

llama.cpp and ggml are the work of Georgi Gerganov and the ggml authors, a community of many contributors ([AUTHORS](https://github.com/ggml-org/llama.cpp/blob/master/AUTHORS)). Thank you for building it and for sharing it under a license that makes ports like this possible. The credit for the software belongs to them. This repository only adds what is needed to run it on AIX, and more use of MMA.

These parts come from other people. The patches change or port them:

| Part | Origin |
|---|---|
| `llamafile/sgemm.cpp`, with the MMA kernels it already had | llamafile, by Justine Tunney and Mozilla, and later llama.cpp contributors |
| The tiled kernels in `ggml-cpu/tiled/` and their design | llama.cpp contributors |
| The method of the vector exp in patch 0006 | the versions for other CPUs in llama.cpp, adapted there from Arm Optimized Routines (Copyright Arm Limited) |
| `tests/q8-mulmat-id.cpp` and `tests/tiled-mulmat-small.cpp`, except `main()` and one tolerance | `tests/test-tiled-mulmat.cpp` of llama.cpp |

Mistakes in the patches are mine. **Please report problems with this port here, not to the llama.cpp project.**

## How this was made

The code was written by [Claude Code](https://claude.com/claude-code), the AI coding tool of Anthropic, and directed by okajimamas. That covers the changes in all patches, `compat/malloc0.c`, the scripts, the other tests and these documents. It does not cover the parts listed under Credits.

Please review the code before you rely on it.

## Build

You need Clang 22 and libc++ 22 for AIX, CMake, Ninja, Git and Python 3. None of these is included here. The build also links one small object file from [compat/](compat/README.md).

```sh
. /path/to/patches-for-llama-cpp-on-aix/scripts/env.sh
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout b3c478156041f545dc4f36a036e1a283ccac62b2
for p in /path/to/patches-for-llama-cpp-on-aix/patches/*.patch; do git apply "$p" || break; done

/opt/llvm-22/bin/clang -maix64 -O2 -fno-builtin -ffunction-sections -c /path/to/patches-for-llama-cpp-on-aix/compat/malloc0.c -o malloc0.o
export LIBCXX=/path/to/libcxx-22 MALLOC0_OBJ=$PWD/malloc0.o
/path/to/patches-for-llama-cpp-on-aix/scripts/configure.sh . build
ninja -C build llama-cli llama-server llama-bench
```

Run all of this in one shell. `env.sh` sets `PATH` and `OBJECT_MODE=64`. Without `OBJECT_MODE=64`, the static libraries come out empty and the link fails. If that happened, delete the `build` directory and start again.

## Models

The GGUF files on the usual download sites are little endian. Convert a copy (the script changes the file in place, and needs numpy and tqdm):

```sh
python3 gguf-py/gguf/scripts/gguf_convert_endian.py model-copy.gguf big
```

No models are included here.

## Run

```sh
LDR_CNTRL=DATAPSIZE=64K@TEXTPSIZE=64K@STACKPSIZE=64K@SHMPSIZE=64K \
  build/bin/llama-cli -m model.gguf -lm none -t 10 -C 0x04040404040404040404 --cpu-strict 1
```

- `LDR_CNTRL` selects 64 KB pages for this process.
- `-lm none` reads the model into memory instead of mapping the file.
- `-C` with `--cpu-strict 1` binds the threads to logical CPUs. With SMT8, two hex digits stand for one core. The example uses one hardware thread on each of 10 cores. Match `-t` to the number of bits in the mask: a mask that covers a single core puts all threads on that core.
- `GGML_CPU_TILED_MM=0` turns off the tiled kernels, to compare results.

Check the free memory before you load a large model. `ulimit -d` limits what the process can take.

## Patches

Apply them in order. Each one builds on those before it.

| Patch | Content |
|---|---|
| 0001 | Fixes for AIX, big endian and Clang, including wrong results |
| 0002 | MMA kernels for the K-quant and IQ types and for `MUL_MAT_ID`. Fixes wrong big-endian results for Q5_K, IQ1_S and IQ3 |
| 0003 | Lower SMT priority for threads that wait. The effect was not confirmed |
| 0004, 0005 | Reworked kernels and unpacking for the K-quant and IQ types |
| 0006 | Vector exp for sigmoid, silu and softmax. `RMS_NORM` runs on all threads |
| 0007 | Threads take the work of the experts in small groups |
| 0008 | MMA for the matrix multiply of flash attention |
| 0009 | Q8_0 and Q4_0: reuse of packed weights, MMA for uneven sizes |
| 0010 | MMA for experts with Q8_0 weights |
| 0011 | `--cpu-mask` and `--cpu-strict` on AIX, with `bindprocessor` |
| 0012 | Larger read size when a model is loaded on AIX |
| 0013 | The method of 0009 for BF16 and F16 |
| 0014 | The draft model runs on the threads of the main model. Fixes a hang with bound threads on AIX |
| 0015 | Smaller work units for `GATED_DELTA_NET`, Q8_0 experts, F32 matrix multiply and type conversion |
| 0016, 0018 | Small ops run on one thread without a barrier between them. Barrier in groups of 8 threads. 0018 corrects the limit set in 0016 |
| 0017 | 128-byte cache lines on POWER |
| 0019 | Vector code for the preparation of flash attention and for F16 conversion |
| 0020 | MMA for flash attention with lists of K/V rows |
| 0021 | Fewer page faults on AIX: touch the compute buffer early, read lazily mapped rows with `pread` |
| 0022 | `GATED_DELTA_NET` in blocks of 16 tokens with MMA, vector sigmoid |
| 0023 | Less packing and an even split of the MMA matrix multiplies |
| 0024 | Q8_0 and Q4_0: fixes NaN results for activations above about 65,500. Part of this came from 0009 and 0010 |
| 0025 | Works around a clang 22 error on big-endian POWER9 and later that breaks models whose token table is Q4_K or Q5_K |

## What was tested

On AIX 7.3 TL4, two POWER11 machines, Clang 22.1.8:

- the build
- chat with Qwen4 35B-A3B
- `llama-server`: chat and a tool call
- `test-backend-ops`, all operations, with patch 0024. One `POOL_2D` test out of 29,759 fails. The cause seems to be in the test itself, which was not confirmed. That program can miss errors, so [tests/](tests/) has more checks.

The build has no web UI and no OpenSSL. Some patches also change code that other CPUs use.

## License

MIT, the same as llama.cpp. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

IBM, AIX, Power, POWER10 and POWER11 are trademarks of International Business Machines Corporation, registered in many jurisdictions worldwide. Other names may be trademarks of their owners.
