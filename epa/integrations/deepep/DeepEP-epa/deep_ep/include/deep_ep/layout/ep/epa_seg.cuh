#pragma once

// EPArena segment (expanded layout, no CPU sync): recv_x is kept in pages of P rows (P =
// expert_alignment) at the tail of the EP buffer, and y is leased into the same pages by GEMM 2.
// Each expert keeps its pages across calls; a page table maps every logical tile (P rows of
// the expanded layout) to its page. Tiles past this GPU's pages use pages that other GPUs lend
// this call. The dispatch notify block builds the table, the copy epilogue writes rows through
// it, the GEMMs read and write through it, and combine reads y through it.
//
// The header format, the tables and the row lookup belong to EPArena (epa/segment.cuh), so a
// GEMM can read the same rows (epa::RowPull, or a page map) without knowing DeepEP.
#include <epa/segment.cuh>

namespace deep_ep::layout {

using EPASeg = ::epa::Segment;

}  // namespace deep_ep::layout
