"""Lab 4.2: PagedAttention KV Cache Manager + SGLang-style RadixAttention Prefix Cache.

Implements from scratch in PyTorch:
  Part A — PagedAttention KV Cache Manager (vLLM):
    - Physical KV pool: `[num_blocks, block_size, n_kv_heads, head_dim]`
    - `BlockAllocator` with reference counting and Copy-on-Write (CoW)
    - `PagedKVCacheManager` with `BlockTable`, zero-copy `fork_sequence` (parallel
      sampling / beam search), and automatic CoW on write to shared blocks
    - `paged_attention_forward`: real block-wise online-softmax GQA attention kernel
      verified numerically identical (< 1e-5) to contiguous dense PyTorch attention!

  Part B — RadixAttention Prefix Cache (SGLang):
    - Compressed Radix Tree (`RadixPrefixCache`) supporting arbitrary `block_size >= 1`
    - Longest shared prefix matching with dynamic edge splitting
    - Zero-copy KV block reuse integrated with `BlockAllocator` reference counting
    - Active request lock pins (`lock_node` / `unlock_node`) + LRU leaf eviction!

Run standalone:
    python lab4_2_paged_attention_radix_cache.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import heapq
import math
import torch
import torch.nn.functional as F


class KVOutOfMemoryError(RuntimeError):
    """Raised when the physical KV block pool has no free blocks left."""


# =============================================================================
# Part A: PagedAttention KV Cache Manager & Online-Softmax Attention Kernel
# =============================================================================


class BlockAllocator:
    """Physical KV block allocator with reference counting and Copy-on-Write."""

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive.")
        self.num_blocks = num_blocks
        # Stack of free physical block IDs (pop low IDs first for readability)
        self._free_blocks: List[int] = list(range(num_blocks - 1, -1, -1))
        self.ref_counts: Dict[int, int] = {bid: 0 for bid in range(num_blocks)}

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self._free_blocks)

    def allocate(self) -> int:
        if not self._free_blocks:
            raise KVOutOfMemoryError(
                f"No free KV blocks available (pool size = {self.num_blocks})."
            )
        bid = self._free_blocks.pop()
        self.ref_counts[bid] = 1
        return bid

    def retain(self, block_id: int) -> None:
        if self.ref_counts[block_id] <= 0:
            raise ValueError(f"Cannot retain unallocated block {block_id}.")
        self.ref_counts[block_id] += 1

    def release(self, block_id: int) -> bool:
        """Decrement refcount; returns True if block was freed back to the pool."""
        if self.ref_counts[block_id] <= 0:
            raise ValueError(f"Double-free detected on block {block_id}.")
        self.ref_counts[block_id] -= 1
        if self.ref_counts[block_id] == 0:
            self._free_blocks.append(block_id)
            return True
        return False

    def is_shared(self, block_id: int) -> bool:
        return self.ref_counts[block_id] > 1


@dataclass
class BlockTable:
    """Logical-to-physical block mapping for a single sequence."""

    seq_id: int
    physical_blocks: List[int] = field(default_factory=list)
    seq_len: int = 0


class PagedKVCacheManager:
    """vLLM-style PagedAttention KV cache manager with GQA and Copy-on-Write fork."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        self.allocator = BlockAllocator(num_blocks)
        self.k_cache = torch.zeros(
            (num_blocks, block_size, n_kv_heads, head_dim), dtype=dtype, device=device
        )
        self.v_cache = torch.zeros(
            (num_blocks, block_size, n_kv_heads, head_dim), dtype=dtype, device=device
        )
        self.tables: Dict[int, BlockTable] = {}
        self.cow_copies_triggered: int = 0

    def create_sequence(
        self,
        seq_id: int,
        shared_prefix_blocks: Optional[List[int]] = None,
        shared_prefix_len: int = 0,
    ) -> BlockTable:
        """Register a new sequence, optionally reusing cached prefix blocks zero-copy."""
        if seq_id in self.tables:
            raise ValueError(f"Sequence {seq_id} already exists.")
        blocks: List[int] = []
        if shared_prefix_blocks:
            for bid in shared_prefix_blocks:
                self.allocator.retain(bid)
                blocks.append(bid)
        table = BlockTable(
            seq_id=seq_id, physical_blocks=blocks, seq_len=shared_prefix_len
        )
        self.tables[seq_id] = table
        return table

    def _copy_on_write_block(self, old_bid: int) -> int:
        """Clone physical block iff shared (ref_count > 1); otherwise reuse in-place."""
        if not self.allocator.is_shared(old_bid):
            return old_bid
        new_bid = self.allocator.allocate()
        self.k_cache[new_bid].copy_(self.k_cache[old_bid])
        self.v_cache[new_bid].copy_(self.v_cache[old_bid])
        self.allocator.release(old_bid)
        self.cow_copies_triggered += 1
        return new_bid

    def append_tokens(
        self, seq_id: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> None:
        """Append `[num_new, n_kv_heads, head_dim]` K/V states into paged blocks.

        Automatically triggers Copy-on-Write if writing into a partially filled tail
        block that is shared with another sequence (e.g., after `fork_sequence`).
        """
        if k_new.shape != v_new.shape or k_new.ndim != 3:
            raise ValueError("k_new and v_new must have shape [num_new, n_kv_heads, head_dim].")
        if k_new.shape[1] != self.n_kv_heads or k_new.shape[2] != self.head_dim:
            raise ValueError(
                f"Expected KV head shape ({self.n_kv_heads}, {self.head_dim}), "
                f"got {tuple(k_new.shape[1:])}."
            )

        table = self.tables[seq_id]
        num_new = k_new.shape[0]
        written = 0

        while written < num_new:
            pos = table.seq_len
            logical_idx = pos // self.block_size
            slot_offset = pos % self.block_size

            if logical_idx == len(table.physical_blocks):
                # Need a fresh physical block
                phys_bid = self.allocator.allocate()
                table.physical_blocks.append(phys_bid)
            else:
                # Writing into an existing partially filled block -> check CoW!
                phys_bid = table.physical_blocks[logical_idx]
                if self.allocator.is_shared(phys_bid):
                    phys_bid = self._copy_on_write_block(phys_bid)
                    table.physical_blocks[logical_idx] = phys_bid

            chunk = min(self.block_size - slot_offset, num_new - written)
            self.k_cache[phys_bid, slot_offset : slot_offset + chunk].copy_(
                k_new[written : written + chunk]
            )
            self.v_cache[phys_bid, slot_offset : slot_offset + chunk].copy_(
                v_new[written : written + chunk]
            )
            table.seq_len += chunk
            written += chunk

    def fork_sequence(self, src_seq_id: int, dst_seq_id: int) -> BlockTable:
        """Zero-copy CoW fork (e.g., parallel sampling `n > 1` or beam search)."""
        if dst_seq_id in self.tables:
            raise ValueError(f"Destination sequence {dst_seq_id} already exists.")
        src = self.tables[src_seq_id]
        for bid in src.physical_blocks:
            self.allocator.retain(bid)
        dst = BlockTable(
            seq_id=dst_seq_id,
            physical_blocks=list(src.physical_blocks),
            seq_len=src.seq_len,
        )
        self.tables[dst_seq_id] = dst
        return dst

    def free_sequence(self, seq_id: int) -> None:
        table = self.tables.pop(seq_id)
        for bid in table.physical_blocks:
            self.allocator.release(bid)

    def get_padded_block_tables(
        self, seq_ids: List[int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build padded `[B, max_num_blocks]` block table and `[B]` seq_lens tensors."""
        max_blocks = max(len(self.tables[sid].physical_blocks) for sid in seq_ids)
        bt = torch.full((len(seq_ids), max_blocks), -1, dtype=torch.long, device=self.device)
        lens = torch.zeros(len(seq_ids), dtype=torch.long, device=self.device)
        for i, sid in enumerate(seq_ids):
            t = self.tables[sid]
            bt[i, : len(t.physical_blocks)] = torch.tensor(
                t.physical_blocks, dtype=torch.long, device=self.device
            )
            lens[i] = t.seq_len
        return bt, lens

    def fragmentation_stats(self, max_model_len: int) -> Dict[str, float]:
        """Compare internal fragmentation of PagedAttention vs static contiguous allocation."""
        total_tokens = sum(t.seq_len for t in self.tables.values())
        total_paged_capacity = self.allocator.num_used_blocks * self.block_size
        static_reserved_capacity = len(self.tables) * max_model_len
        paged_waste_pct = (
            100.0 * max(0, total_paged_capacity - total_tokens) / max(total_paged_capacity, 1)
        )
        static_waste_pct = (
            100.0
            * max(0, static_reserved_capacity - total_tokens)
            / max(static_reserved_capacity, 1)
        )
        return {
            "active_tokens": float(total_tokens),
            "physical_blocks_used": float(self.allocator.num_used_blocks),
            "paged_waste_pct": paged_waste_pct,
            "static_waste_pct": static_waste_pct,
        }


def paged_attention_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Real PyTorch PagedAttention decode forward using block-wise online softmax.

    Never materializes a contiguous KV tensor — iterates over non-contiguous
    physical blocks via `block_tables` just like vLLM / FlashAttention paged kernels.

    Args:
        q: Query tensor of shape `[batch, n_q_heads, head_dim]`.
        k_cache: Physical K cache `[num_blocks, block_size, n_kv_heads, head_dim]`.
        v_cache: Physical V cache `[num_blocks, block_size, n_kv_heads, head_dim]`.
        block_tables: Int64 tensor `[batch, max_num_blocks]` of physical block IDs.
        seq_lens: Int64 tensor `[batch]` of actual KV sequence lengths.
        scale: Optional softmax scale (defaults to `1 / sqrt(head_dim)`).

    Returns:
        Attention output `[batch, n_q_heads, head_dim]`.
    """
    batch_size, n_q_heads, head_dim = q.shape
    _, block_size, n_kv_heads, cache_dim = k_cache.shape
    if cache_dim != head_dim:
        raise ValueError(f"Head dim mismatch: q={head_dim} vs cache={cache_dim}")
    if n_q_heads % n_kv_heads != 0:
        raise ValueError(f"n_q_heads ({n_q_heads}) must be divisible by n_kv_heads ({n_kv_heads}).")

    gqa_group = n_q_heads // n_kv_heads
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)

    for b in range(batch_size):
        seq_len = int(seq_lens[b].item())
        if seq_len == 0:
            out[b].zero_()
            continue

        q_b = q[b].float()  # [n_q_heads, head_dim]
        num_logical_blocks = (seq_len + block_size - 1) // block_size

        # Running online softmax state in FP32 for numerical stability
        m_prev = torch.full((n_q_heads,), float("-inf"), dtype=torch.float32, device=q.device)
        l_prev = torch.zeros((n_q_heads,), dtype=torch.float32, device=q.device)
        acc = torch.zeros((n_q_heads, head_dim), dtype=torch.float32, device=q.device)

        for logical_idx in range(num_logical_blocks):
            phys_bid = int(block_tables[b, logical_idx].item())
            valid = min(block_size, seq_len - logical_idx * block_size)

            # Fetch slice from non-contiguous physical block: [valid, n_kv_heads, head_dim]
            k_blk = k_cache[phys_bid, :valid].float()
            v_blk = v_cache[phys_bid, :valid].float()

            if gqa_group > 1:
                k_blk = k_blk.repeat_interleave(gqa_group, dim=1)
                v_blk = v_blk.repeat_interleave(gqa_group, dim=1)

            # Attention logits: [n_q_heads, valid]
            scores = torch.einsum("hd,thd->ht", q_b, k_blk) * scale

            # Online softmax merge (Milakov & Gimelshein / FlashAttention update)
            blk_max = scores.max(dim=-1).values
            m_new = torch.maximum(m_prev, blk_max)
            alpha = torch.exp(m_prev - m_new)
            p_blk = torch.exp(scores - m_new.unsqueeze(-1))

            l_new = l_prev * alpha + p_blk.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.einsum("ht,thd->hd", p_blk, v_blk)

            m_prev = m_new
            l_prev = l_new

        out[b] = (acc / l_prev.unsqueeze(-1)).to(q.dtype)

    return out


def dense_attention_reference(
    q: torch.Tensor,
    k_seqs: List[torch.Tensor],
    v_seqs: List[torch.Tensor],
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Contiguous dense reference attention for numerical verification."""
    batch_size, n_q_heads, head_dim = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    out = torch.empty_like(q)
    for b in range(batch_size):
        k_b = k_seqs[b].float()  # [seq_len, n_kv_heads, head_dim]
        v_b = v_seqs[b].float()
        gqa_group = n_q_heads // k_b.shape[1]
        if gqa_group > 1:
            k_b = k_b.repeat_interleave(gqa_group, dim=1)
            v_b = v_b.repeat_interleave(gqa_group, dim=1)
        # [1, n_q_heads, 1, head_dim] x [1, n_q_heads, seq_len, head_dim]
        q_4d = q[b].float().unsqueeze(0).unsqueeze(2)
        k_4d = k_b.permute(1, 0, 2).unsqueeze(0)
        v_4d = v_b.permute(1, 0, 2).unsqueeze(0)
        attn = F.scaled_dot_product_attention(q_4d, k_4d, v_4d, scale=scale)
        out[b] = attn.squeeze(0).squeeze(1).to(q.dtype)
    return out


# =============================================================================
# Part B: SGLang-style RadixAttention Prefix Cache (Compressed Radix Tree + LRU)
# =============================================================================


@dataclass
class RadixNode:
    """Node in a compressed Radix Tree holding a contiguous chunk of cached KV blocks."""

    node_id: int
    key: Tuple[int, ...] = ()  # Length is always a multiple of `block_size`
    block_ids: List[int] = field(default_factory=list)
    parent: Optional["RadixNode"] = None
    children: Dict[Tuple[int, ...], "RadixNode"] = field(default_factory=dict)
    lock_ref: int = 0  # > 0 means pinned by active running request(s); never evict!
    last_access_time: int = 0

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


@dataclass
class PrefixMatchResult:
    matched_tokens: int
    matched_block_ids: List[int]
    last_node: RadixNode


class RadixPrefixCache:
    """SGLang-style RadixAttention prefix tree with zero-copy block reuse & LRU eviction.

    Each edge key is a sequence of token blocks (size = `block_size` tokens per block).
    When `block_size == 1`, matches at exact token granularity (like SGLang default).
    When `block_size > 1`, matches at physical KV page boundaries (aligning seamlessly
    with `PagedKVCacheManager`).
    """

    def __init__(self, allocator: BlockAllocator, block_size: int = 4) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive.")
        self.allocator = allocator
        self.block_size = block_size
        self._next_node_id = 1
        self._clock = 0
        self.root = RadixNode(node_id=0, key=(), block_ids=[], lock_ref=1, last_access_time=0)
        self.evicted_blocks_total = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _first_block_key(self, tokens: Tuple[int, ...]) -> Tuple[int, ...]:
        return tokens[: self.block_size]

    def _common_block_prefix_len(
        self, a: Tuple[int, ...], b: Tuple[int, ...]
    ) -> int:
        """Return longest common prefix length in tokens, aligned to `block_size`."""
        max_blocks = min(len(a), len(b)) // self.block_size
        matched_blocks = 0
        for blk in range(max_blocks):
            s = blk * self.block_size
            e = s + self.block_size
            if a[s:e] == b[s:e]:
                matched_blocks += 1
            else:
                break
        return matched_blocks * self.block_size

    def _split_node(self, child: RadixNode, split_tok_len: int) -> RadixNode:
        """Split edge `parent -> child` into `parent -> mid -> child` at `split_tok_len`."""
        assert child.parent is not None
        assert 0 < split_tok_len < len(child.key)
        assert split_tok_len % self.block_size == 0

        parent = child.parent
        split_blk = split_tok_len // self.block_size

        mid = RadixNode(
            node_id=self._next_node_id,
            key=child.key[:split_tok_len],
            block_ids=child.block_ids[:split_blk],
            parent=parent,
            children={},
            lock_ref=child.lock_ref,
            last_access_time=child.last_access_time,
        )
        self._next_node_id += 1

        # Trim existing child to suffix
        child.key = child.key[split_tok_len:]
        child.block_ids = child.block_ids[split_blk:]
        child.parent = mid

        # Re-wire dictionaries
        mid.children[self._first_block_key(child.key)] = child
        parent.children[self._first_block_key(mid.key)] = mid
        return mid

    def match_prefix(self, token_ids: List[int]) -> PrefixMatchResult:
        """Find longest cached prefix, splitting edges if needed, and update LRU timestamps."""
        usable_len = (len(token_ids) // self.block_size) * self.block_size
        key = tuple(token_ids[:usable_len])
        now = self._tick()

        node = self.root
        node.last_access_time = now
        matched_blocks: List[int] = []
        offset = 0

        while offset < len(key):
            first_blk = key[offset : offset + self.block_size]
            child = node.children.get(first_blk)
            if child is None:
                break

            common = self._common_block_prefix_len(key[offset:], child.key)
            if common == 0:
                break

            if common < len(child.key):
                # Partial edge match -> split node so prefix terminates at an exact node
                child = self._split_node(child, common)

            child.last_access_time = now
            matched_blocks.extend(child.block_ids)
            offset += common
            node = child

        return PrefixMatchResult(
            matched_tokens=offset,
            matched_block_ids=matched_blocks,
            last_node=node,
        )

    def insert(self, token_ids: List[int], block_ids: List[int]) -> RadixNode:
        """Insert full-block prefix `(token_ids, block_ids)` into the Radix Tree.

        Retains physical blocks in `self.allocator` for newly cached segments so
        the cache owns a reference independent of any individual request's lifetime.
        """
        usable_blocks = min(len(token_ids) // self.block_size, len(block_ids))
        key = tuple(token_ids[: usable_blocks * self.block_size])
        blocks = list(block_ids[:usable_blocks])
        now = self._tick()

        node = self.root
        node.last_access_time = now
        offset = 0

        while offset < len(key):
            first_blk = key[offset : offset + self.block_size]
            child = node.children.get(first_blk)
            if child is None:
                # Attach new leaf carrying the remaining suffix
                rem_key = key[offset:]
                rem_blocks = blocks[offset // self.block_size :]
                for bid in rem_blocks:
                    self.allocator.retain(bid)
                new_node = RadixNode(
                    node_id=self._next_node_id,
                    key=rem_key,
                    block_ids=rem_blocks,
                    parent=node,
                    last_access_time=now,
                )
                self._next_node_id += 1
                node.children[first_blk] = new_node
                return new_node

            common = self._common_block_prefix_len(key[offset:], child.key)
            if common < len(child.key):
                child = self._split_node(child, common)

            child.last_access_time = now
            offset += common
            node = child

        return node

    def lock_node(self, node: RadixNode) -> None:
        """Pin all nodes from `node` up to root so LRU eviction cannot reclaim them."""
        cur: Optional[RadixNode] = node
        while cur is not None and cur is not self.root:
            cur.lock_ref += 1
            cur = cur.parent

    def unlock_node(self, node: RadixNode) -> None:
        """Release active request pin along path from `node` to root."""
        cur: Optional[RadixNode] = node
        while cur is not None and cur is not self.root:
            if cur.lock_ref <= 0:
                raise ValueError(f"Lock underflow on RadixNode {cur.node_id}.")
            cur.lock_ref -= 1
            cur = cur.parent

    def total_cached_blocks(self) -> int:
        total = 0
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            total += len(n.block_ids)
            stack.extend(n.children.values())
        return total

    def evict(self, num_blocks_needed: int) -> int:
        """LRU leaf eviction: free oldest unlocked leaves until `num_blocks_needed` freed.

        When evicting a leaf makes its parent a new unlocked leaf, the parent
        immediately becomes eligible for eviction in LRU order.
        """
        if num_blocks_needed <= 0:
            return 0

        # Collect all currently evictable leaves in a min-heap by (last_access_time, node_id)
        heap: List[Tuple[int, int, RadixNode]] = []
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            if n.is_leaf:
                if n.lock_ref == 0:
                    heapq.heappush(heap, (n.last_access_time, n.node_id, n))
            else:
                stack.extend(n.children.values())

        evicted = 0
        while evicted < num_blocks_needed and heap:
            _, _, leaf = heapq.heappop(heap)
            if not leaf.is_leaf or leaf.lock_ref > 0 or leaf.parent is None:
                continue

            parent = leaf.parent
            edge_key = self._first_block_key(leaf.key)
            parent.children.pop(edge_key, None)
            leaf.parent = None

            for bid in leaf.block_ids:
                self.allocator.release(bid)
                evicted += 1
                self.evicted_blocks_total += 1

            # Cascade: if parent is now an unlocked non-root leaf, push it onto the heap
            if parent is not self.root and parent.is_leaf and parent.lock_ref == 0:
                heapq.heappush(heap, (parent.last_access_time, parent.node_id, parent))

        return evicted


def demo_paged_attention_and_cow() -> None:
    torch.manual_seed(0)
    block_size = 4
    n_q_heads = 8
    n_kv_heads = 2  # 4:1 GQA
    head_dim = 32
    mgr = PagedKVCacheManager(
        num_blocks=64, block_size=block_size, n_kv_heads=n_kv_heads, head_dim=head_dim
    )

    # Sequence 0: prompt of 10 tokens (2 full blocks + 2 tokens in 3rd block)
    k0 = torch.randn(10, n_kv_heads, head_dim)
    v0 = torch.randn(10, n_kv_heads, head_dim)
    mgr.create_sequence(seq_id=0)
    mgr.append_tokens(0, k0, v0)

    # Zero-copy fork Sequence 0 -> Sequence 1 (parallel sampling!)
    mgr.fork_sequence(src_seq_id=0, dst_seq_id=1)
    assert mgr.cow_copies_triggered == 0
    blocks_after_fork = mgr.allocator.num_used_blocks

    # Now both branches diverge with different generated tokens (triggers CoW on tail block!)
    k0_step = torch.randn(3, n_kv_heads, head_dim)
    v0_step = torch.randn(3, n_kv_heads, head_dim)
    k1_step = torch.randn(5, n_kv_heads, head_dim)
    v1_step = torch.randn(5, n_kv_heads, head_dim)
    mgr.append_tokens(0, k0_step, v0_step)
    mgr.append_tokens(1, k1_step, v1_step)

    q = torch.randn(2, n_q_heads, head_dim)
    bt, lens = mgr.get_padded_block_tables([0, 1])
    out_paged = paged_attention_forward(q, mgr.k_cache, mgr.v_cache, bt, lens)
    out_dense = dense_attention_reference(
        q,
        k_seqs=[torch.cat([k0, k0_step], dim=0), torch.cat([k0, k1_step], dim=0)],
        v_seqs=[torch.cat([v0, v0_step], dim=0), torch.cat([v0, v1_step], dim=0)],
    )
    max_err = (out_paged - out_dense).abs().max().item()

    frag = mgr.fragmentation_stats(max_model_len=2048)
    print("=== Lab 4.2 Part A: PagedAttention + Copy-on-Write Verification ===")
    print(f"Physical blocks after fork (2 seqs sharing 10 tokens): {blocks_after_fork} blocks")
    print(f"CoW block copies triggered on branch divergence:       {mgr.cow_copies_triggered}")
    print(f"Max |PagedAttention - DenseAttention| (GQA 8q/2kv):    {max_err:.2e}")
    print(
        f"Memory waste: Paged={frag['paged_waste_pct']:.1f}% vs "
        f"Static(2048)={frag['static_waste_pct']:.1f}%\n"
    )


def demo_radix_prefix_cache() -> None:
    block_size = 4
    n_kv_heads, head_dim = 2, 16
    # Intentionally tight KV pool (32 blocks = 128 tokens) to trigger LRU eviction!
    mgr = PagedKVCacheManager(
        num_blocks=32, block_size=block_size, n_kv_heads=n_kv_heads, head_dim=head_dim
    )
    radix = RadixPrefixCache(mgr.allocator, block_size=block_size)

    sys_prompt_a = list(range(100, 124))  # 24 tokens = 6 blocks
    sys_prompt_b = list(range(200, 224))  # 24 tokens = 6 blocks

    workload = [
        # Multi-turn chat sharing sys_prompt_a
        sys_prompt_a + list(range(1000, 1016)),
        sys_prompt_a + list(range(1000, 1016)) + list(range(1016, 1032)),
        sys_prompt_a + list(range(1000, 1016)) + list(range(1016, 1032)) + list(range(1032, 1044)),
        # Another user on sys_prompt_b
        sys_prompt_b + list(range(2000, 2020)),
        sys_prompt_b + list(range(2000, 2020)) + list(range(2020, 2036)),
        # Back to sys_prompt_a (tests LRU keeping hot prefix vs evicting cold branches)
        sys_prompt_a + list(range(3000, 3016)),
        sys_prompt_a + list(range(1000, 1016)) + list(range(4000, 4012)),
    ]

    total_prompt_tokens = 0
    total_cache_hits = 0

    for req_id, prompt in enumerate(workload):
        match = radix.match_prefix(prompt)
        radix.lock_node(match.last_node)

        remaining_tokens = len(prompt) - match.matched_tokens
        blocks_needed = (remaining_tokens + block_size - 1) // block_size
        if mgr.allocator.num_free_blocks < blocks_needed:
            radix.evict(blocks_needed - mgr.allocator.num_free_blocks)

        mgr.create_sequence(
            req_id,
            shared_prefix_blocks=match.matched_block_ids,
            shared_prefix_len=match.matched_tokens,
        )
        if remaining_tokens > 0:
            k_rem = torch.randn(remaining_tokens, n_kv_heads, head_dim)
            v_rem = torch.randn(remaining_tokens, n_kv_heads, head_dim)
            mgr.append_tokens(req_id, k_rem, v_rem)

        # Insert full sequence prefix into Radix Tree, then finish request & unlock
        radix.insert(prompt, mgr.tables[req_id].physical_blocks)
        radix.unlock_node(match.last_node)
        mgr.free_sequence(req_id)

        total_prompt_tokens += len(prompt)
        total_cache_hits += match.matched_tokens

    hit_rate = 100.0 * total_cache_hits / max(total_prompt_tokens, 1)
    print("=== Lab 4.2 Part B: SGLang-style RadixAttention Prefix Cache ===")
    print(f"Total prompt tokens processed:  {total_prompt_tokens}")
    print(f"Prefix cache hit tokens:        {total_cache_hits} ({hit_rate:.1f}% prefill skipped!)")
    print(f"Cached blocks currently held:   {radix.total_cached_blocks()} / {mgr.num_blocks}")
    print(f"Total blocks reclaimed by LRU:  {radix.evicted_blocks_total}")


def main() -> None:
    demo_paged_attention_and_cow()
    demo_radix_prefix_cache()


if __name__ == "__main__":
    main()
