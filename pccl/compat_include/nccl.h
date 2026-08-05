// Frontier/ROCm compatibility shim.
//
// pccl's sources do #include "nccl.h" on both the CUDA and the ROCm path, and
// torch's hipify does NOT rewrite that include. ROCm has no nccl.h: the API
// (ncclSend, ncclRecv, ncclComm_t, ...) lives in rccl.h, which ROCm >= 7.0
// installs at include/rccl/rccl.h rather than at include/rccl.h.
//
// This header is put on the include path ahead of everything else so the
// unmodified #include "nccl.h" resolves. Nothing else is changed.
#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM) || defined(__HIP__)
#if __has_include(<rccl/rccl.h>)
#include <rccl/rccl.h>
#elif __has_include(<rccl.h>)
#include <rccl.h>
#else
#error "ROCm build: neither <rccl/rccl.h> nor <rccl.h> was found."
#endif
#else
#error "This shim is for ROCm builds only; use the real nccl.h on CUDA."
#endif
