# Tests

Small stand-alone checks that were written while making the patches. They are rough tools, not a test suite. They exist because `test-backend-ops` compares some CPU ops with a reference that uses the same vector code, so it cannot see an error in that code.

| File | What it checks |
|---|---|
| `vec-dot-vs-generic.cpp` | dot products of the quantized types, vector code against the generic C code |
| `quant-roundtrip.cpp` | converts values to every quantized type and back, against the errors on x86-64 (finds the compiler error of patch 0025) |
| `mma-mulmat.cpp` | `MUL_MAT` with Q8_0, Q4_0, BF16 and F16 weights against a scalar reference (with arguments `type k m n threads seconds` it is a timing loop) |
| `tiled-mulmat-small.cpp` | small and uneven sizes in the tiled kernels. The argument is the number of a `ggml_type`, for example 12 for Q4_K |
| `q8-mulmat-id.cpp` | `MUL_MAT_ID` with Q8_0 experts |
| `attention-gemm.cpp` | the matrix multiply of flash attention against a plain loop |
| `vector-math.cpp` | the ops that use the vector exp |
| `thread-sharing.cpp` | writes the results of the changed ops to a file (`out.bin`), or compares them with a file from another build or thread count (`-c ref.bin`) |

Build llama.cpp first, then link a test with its static libraries. This is the command for big-endian Linux with GCC, where the results also run under qemu:

```sh
S=llama.cpp B=llama.cpp/build
powerpc64-linux-gnu-g++ -O2 -std=gnu++17 -mcpu=power10 -static \
  -I$S/ggml/include -I$S/ggml/src -I$S/ggml/src/ggml-cpu tests/mma-mulmat.cpp \
  $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a $B/ggml/src/libggml-cpu.a \
  -fopenmp -lpthread -o mma-mulmat
```

On AIX, with `LIBCXX` and `MALLOC0_OBJ` set as for `scripts/configure.sh`:

```sh
/opt/llvm-22/bin/clang++ -m64 -D__LIBC_NO_CPP_MATH_OVERLOADS__ -nostdinc++ -isystem $LIBCXX/include/c++/v1 \
  -mcpu=power10 -O2 -std=gnu++17 -I$S/ggml/include -I$S/ggml/src -I$S/ggml/src/ggml-cpu tests/attention-gemm.cpp \
  $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a $B/ggml/src/libggml-cpu.a \
  -nostdlib++ -L$LIBCXX/lib -Wl,-blibpath:$LIBCXX/lib:/usr/lib:/lib -Wl,-bbigtoc $MALLOC0_OBJ \
  -lc++ -lc++abi -lunwind -lpthread -o attention-gemm
```
