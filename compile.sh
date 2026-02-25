export OPT_FLAGS="-O3"
#export OPT_FLAGS="-O0 -g"
export ASM_FLAGS=""
#export ASM_FLAGS="-S"

export COMMON_FLAGS="${ASM_FLAGS} ${OPT_FLAGS} -march=rv64gcv_zvl256b -mrvv-vector-bits=zvl -mabi=lp64d -DEIGEN_RISCV64_USE_RVV10 -DEIGEN_RISCV64_DEFAULT_LMUL=1 -Wall"
#export COMMON_FLAGS="${ASM_FLAGS} ${OPT_FLAGS} -march=rv64gcv_zvl128b -mrvv-vector-bits=zvl -mabi=lp64d -DEIGEN_RISCV64_USE_RVV10 -DEIGEN_RISCV64_DEFAULT_LMUL=1 -Wall"
export COMMON_GFLAGS="${COMMON_FLAGS}"

# Linux
riscv64-unknown-linux-gnu-g++ -S ${COMMON_GFLAGS} removeLogicalOpSetVsetivli.cpp -o removeLogicalOpSetVsetivli_gcc.s
riscv64-unknown-linux-gnu-clang++ -S ${COMMON_FLAGS} -Wno-vla-cxx-extension removeLogicalOpSetVsetivli.cpp -o removeLogicalOpSetVsetivli.s
