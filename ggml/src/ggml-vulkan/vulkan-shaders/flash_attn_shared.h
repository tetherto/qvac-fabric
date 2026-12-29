// Values the flash-attention shaders and the Vulkan host must agree on. Preprocessor only, so C++ and GLSL include it.
#ifndef GGML_VK_FLASH_ATTN_SHARED_H
#define GGML_VK_FLASH_ATTN_SHARED_H

// sparse multi-row FA lists (flash_attn_mr_groups.comp): per workgroup, a 4-int header (the group count, padded to
// whole 16-key tiles) then the kept 4-key groups; FA_SHARED_FLAG_MR_GROUPS is the pipeline flag that reads them
#define FA_SHARED_MR_GROUP_KEYS      4
#define FA_SHARED_MR_GROUPS_PER_TILE 4
#define FA_SHARED_MR_GROUPS_HEADER   4
#define FA_SHARED_MR_LIST_ROWS       8 // mask rows per list: the tokens of a multi-row workgroup of eight heads
#define FA_SHARED_FLAG_MR_GROUPS     4194304
// with MR_GROUPS: binding 2 holds V rows, staged per tile into LDS (no V^T scratch)
#define FA_SHARED_FLAG_MR_VSTAGE     262144
// with MR_PREP: binding 3 holds one bit per mask cell (set: 0, clear: -inf), rows padded to whole words
#define FA_SHARED_FLAG_MR_BITS       33554432
// with MR_PREP: binding 4 holds the [query | gate] heads and binding 5 takes the output times sigmoid(gate) as f16 rows,
// FA_SHARED_F16_ROW_PADDING elements apart
#define FA_SHARED_FLAG_MR_GATE       67108864
#define FA_SHARED_F16_ROW_PADDING    32

#define FA_SHARED_FLAG_DIRECT_FULL_K   (1u << 27)
#define FA_SHARED_FLAG_COMPACT_SOFTMAX (1u << 28)
#define FA_SHARED_FLAG_MEDIUM_SOFTMAX  (1u << 29)
#define FA_SHARED_FLAG_FIXED_STRIDES   (1u << 30)
#define FA_SHARED_FLAG_COLUMN_TAIL     (1u << 31)

#endif
