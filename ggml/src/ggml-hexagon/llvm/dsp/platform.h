#pragma once
// Freestanding C environment for the HTP kernels. The control transport
// builds separately against the public FastRPC headers.
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdarg.h>
#include <limits.h>
#include "htp_iface.h"

typedef struct dsp_file FILE;
typedef unsigned char boolean;
typedef uint32_t uint32;
enum {TRUE=1,FALSE=0};
#define assert(test) ((void)0)
#define memcpy __builtin_memcpy
#define memset __builtin_memset
#define memmove __builtin_memmove
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))
#define signbit __builtin_signbit
float frexpf(float,int *);
#define fabsf __builtin_fabsf
#define isfinite __builtin_isfinite
#define isnan __builtin_isnan
#define isinf __builtin_isinf
#define abs __builtin_abs
float sqrtf(float),ceilf(float),floorf(float),sinf(float),cosf(float),expf(float),logf(float),powf(float,float),ldexpf(float,int);
int snprintf(char*,size_t,const char*,...),vsnprintf(char*,size_t,const char*,va_list);
size_t strlcpy(char*,const char*,size_t);
_Noreturn void abort(void);
void *calloc(size_t,size_t),*memalign(size_t,size_t),*malloc(size_t);
void free(void *);

// Keep DSP logging disabled with the public FARF compile-time switches.
#define FARF_ALWAYS 0
#define FARF_ERROR 0
#define FARF_FATAL 0
#include <HAP_farf.h>
#include "firmware-abi.h"
