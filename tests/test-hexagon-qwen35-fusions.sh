#!/system/bin/sh
# Run on a single Android v79 HTP with HMX. Check dispatch as well as the CPU comparison.
set -eu
ops=${1:-./test-backend-ops}
export GGML_HEXAGON_DEVICES=HTP0 GGML_HEXAGON_NHMX=1 GGML_HEXAGON_PROFILE=1
export GGML_HEXAGON_MM_SELECT=2 OMP_WAIT_POLICY=PASSIVE
unset GGML_HEXAGON_OPFUSION

# Isolate each graph so a different shape cannot satisfy its dispatch check.
check() {
    echo "$1 ($2) expects $3"
    if ! log=$("$ops" test -b HTP0 -o "$1" -p "$2" 2>&1) ||
       ! printf '%s\n' "$log" | grep -qF ' 1/1 tests passed' ||
       ! printf '%s\n' "$log" | grep -qF "profile-op $3|" ||
         printf '%s\n' "$log" | grep -qF "profile-op $4|"; then
        printf '%s\n' "$log" >&2
        exit 1
    fi
}

direct='SSM_CONV+CONCAT+CPY+SILU'
for n in 32 33 128 512; do
    check CONCAT_SSM_CONV_SILU "n_t=$n,.*compact=1" "$direct" CONCAT
done
for shape in 'n_t=31,.*compact=1' 'extra_reader=1,compact=1' 'compact=1,row_pad=32'; do
    check CONCAT_SSM_CONV_SILU "$shape" CONCAT "$direct"
done

paired='MUL_MAT_NX+SWIGLU'
for n in 64 128 512; do
    check MUL_MAT_SWIGLU "n=$n,.*extra_reader=0" "$paired" SWIGLU
done
check MUL_MAT_SWIGLU 'n=32,' SWIGLU "$paired"
check MUL_MAT_SWIGLU 'n=79,' SWIGLU "$paired"
check MUL_MAT_SWIGLU 'extra_reader=1' SWIGLU "$paired"

# The same eligible shape must fall back with HMX matmul disabled.
export GGML_HEXAGON_MM_SELECT=1
check MUL_MAT_SWIGLU 'n=128,.*extra_reader=0' SWIGLU "$paired"
