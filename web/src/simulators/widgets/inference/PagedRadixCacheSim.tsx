import { useState, useMemo } from 'react';
import {
  Database,
  GitFork,
  Plus,
  Trash2,
  RotateCcw,
  Sparkles,
  Lightbulb,
  Layers,
  CheckCircle2,
} from 'lucide-react';

const TOTAL_PHYS_BLOCKS = 24;
const BLOCK_SIZE = 16; // tokens per physical KV block
const CONTIGUOUS_RESERVE_BLOCKS = 6; // traditional static max_seq_len reservation (96 tokens = 6 blocks)

interface PhysBlock {
  id: number;
  label: string;
  tokenCount: number; // 0..BLOCK_SIZE
  refCnt: number; // >0 active, 0 & cached=true means LRU evictable
  cached: boolean;
  prefixKey: string | null;
  lastUsedTick: number;
  cowFlash?: boolean;
  color: string;
}

interface ActiveRequest {
  id: string;
  name: string;
  color: string;
  blockIds: number[];
  promptTokens: number;
  generatedTokens: number;
  cachedHitTokens: number;
  contiguousStart: number | null; // block index in traditional contiguous pool
}

interface RadixNode {
  id: string;
  key: string;
  label: string;
  parentId: string | null;
  blockIds: number[];
  tokens: number;
  hitCount: number;
  lastUsedTick: number;
}

interface SimState {
  tick: number;
  blocks: PhysBlock[];
  requests: ActiveRequest[];
  radixNodes: RadixNode[];
  nextReqNum: number;
  totalPromptTokensProcessed: number;
  totalPrefillTokensSaved: number;
  cowEvents: number;
  evictEvents: number;
  lastActionLog: string;
}

const REQ_COLORS = ['#4f46e5', '#0d9488', '#d97706', '#7c3aed', '#0284c7', '#e11d48'];

function createEmptyBlocks(): PhysBlock[] {
  return Array.from({ length: TOTAL_PHYS_BLOCKS }, (_, i) => ({
    id: i,
    label: '',
    tokenCount: 0,
    refCnt: 0,
    cached: false,
    prefixKey: null,
    lastUsedTick: 0,
    color: '#64748b',
  }));
}

function createInitialState(): SimState {
  // Start with Request A already loaded so the user immediately sees live data,
  // Radix tree, and Contiguous vs Paged comparison on mount.
  const blocks = createEmptyBlocks();
  // Assign non-contiguous physical indices to illustrate PagedAttention freedom
  const sys0 = 2;
  const sys1 = 7;
  const userA = 11;
  const genA = 15;

  blocks[sys0] = {
    id: sys0,
    label: 'Sys#1',
    tokenCount: 16,
    refCnt: 1,
    cached: true,
    prefixKey: 'sys-v1',
    lastUsedTick: 1,
    color: '#4f46e5',
  };
  blocks[sys1] = {
    id: sys1,
    label: 'Sys#2',
    tokenCount: 16,
    refCnt: 1,
    cached: true,
    prefixKey: 'sys-v1',
    lastUsedTick: 1,
    color: '#4f46e5',
  };
  blocks[userA] = {
    id: userA,
    label: 'UsrA',
    tokenCount: 16,
    refCnt: 1,
    cached: true,
    prefixKey: 'sys-v1/user-a',
    lastUsedTick: 1,
    color: '#0d9488',
  };
  blocks[genA] = {
    id: genA,
    label: 'GenA',
    tokenCount: 10,
    refCnt: 1,
    cached: false,
    prefixKey: null,
    lastUsedTick: 1,
    color: '#0d9488',
  };

  const radixNodes: RadixNode[] = [
    {
      id: 'root',
      key: 'root',
      label: 'ROOT',
      parentId: null,
      blockIds: [],
      tokens: 0,
      hitCount: 1,
      lastUsedTick: 1,
    },
    {
      id: 'sys-v1',
      key: 'sys-v1',
      label: 'System Prompt (32 tok)',
      parentId: 'root',
      blockIds: [sys0, sys1],
      tokens: 32,
      hitCount: 0,
      lastUsedTick: 1,
    },
    {
      id: 'sys-v1/user-a',
      key: 'sys-v1/user-a',
      label: 'User A 提问 (16 tok)',
      parentId: 'sys-v1',
      blockIds: [userA],
      tokens: 16,
      hitCount: 0,
      lastUsedTick: 1,
    },
  ];

  const reqA: ActiveRequest = {
    id: 'Req-A',
    name: 'Req-A (System + 问题A)',
    color: '#4f46e5',
    blockIds: [sys0, sys1, userA, genA],
    promptTokens: 48,
    generatedTokens: 10,
    cachedHitTokens: 0,
    contiguousStart: 0,
  };

  return {
    tick: 1,
    blocks,
    requests: [reqA],
    radixNodes,
    nextReqNum: 2,
    totalPromptTokensProcessed: 48,
    totalPrefillTokensSaved: 0,
    cowEvents: 0,
    evictEvents: 0,
    lastActionLog: '已加载初始请求 Req-A（含 32 tok System Prompt + 16 tok 问题 + 10 tok 生成）。尝试点击「同前缀 Req-B」触发 Radix Prefix Hit！',
  };
}

function findContiguousSlot(requests: ActiveRequest[]): number | null {
  const occupied = new Array<boolean>(TOTAL_PHYS_BLOCKS).fill(false);
  for (const r of requests) {
    if (r.contiguousStart !== null) {
      for (let i = r.contiguousStart; i < r.contiguousStart + CONTIGUOUS_RESERVE_BLOCKS; i++) {
        if (i < TOTAL_PHYS_BLOCKS) occupied[i] = true;
      }
    }
  }
  for (let start = 0; start <= TOTAL_PHYS_BLOCKS - CONTIGUOUS_RESERVE_BLOCKS; start++) {
    let fits = true;
    for (let k = 0; k < CONTIGUOUS_RESERVE_BLOCKS; k++) {
      if (occupied[start + k]) {
        fits = false;
        break;
      }
    }
    if (fits) return start;
  }
  return null;
}

// Allocate `count` free physical blocks, evicting LRU cached (refCnt===0) blocks if needed
function allocatePhysicalBlocks(
  blocks: PhysBlock[],
  radixNodes: RadixNode[],
  count: number,
  excludeIds: Set<number> = new Set(),
): { allocated: number[]; evictedNodes: string[]; nextBlocks: PhysBlock[]; nextRadix: RadixNode[] } | null {
  const nextBlocks: PhysBlock[] = blocks.map((b) => ({ ...b, cowFlash: false }));
  let nextRadix = radixNodes.map((n) => ({ ...n, blockIds: [...n.blockIds] }));
  const allocated: number[] = [];
  const evictedNodes: string[] = [];

  // Prefer truly empty (not cached, refCnt=0) blocks in scattered order for visual authenticity
  const emptyCandidates = nextBlocks
    .filter((b) => b.refCnt === 0 && !b.cached && !excludeIds.has(b.id))
    .map((b) => b.id);

  // Use deterministic pseudo-scattered order so PagedAttention looks realistically non-contiguous
  emptyCandidates.sort((a, b) => ((a * 7 + 3) % 24) - ((b * 7 + 3) % 24));

  while (allocated.length < count && emptyCandidates.length > 0) {
    allocated.push(emptyCandidates.shift()!);
  }

  // If still short, evict LRU leaf nodes from Radix Tree whose blocks all have refCnt === 0
  while (allocated.length < count) {
    const parentIds = new Set(nextRadix.map((n) => n.parentId).filter((p): p is string => p !== null));
    const evictableLeaves = nextRadix
      .filter((n) => {
        if (n.id === 'root') return false;
        if (parentIds.has(n.id)) return false;
        return n.blockIds.every((bid) => nextBlocks[bid].refCnt === 0 && !excludeIds.has(bid));
      })
      .sort((a, b) => a.lastUsedTick - b.lastUsedTick);

    if (evictableLeaves.length === 0) {
      // Fallback: check any refCnt===0 cached block directly
      const loose = nextBlocks
        .filter((b) => b.refCnt === 0 && b.cached && !allocated.includes(b.id) && !excludeIds.has(b.id))
        .sort((a, b) => a.lastUsedTick - b.lastUsedTick);
      if (loose.length === 0) return null;
      const victim = loose[0];
      nextBlocks[victim.id] = {
        id: victim.id,
        label: '',
        tokenCount: 0,
        refCnt: 0,
        cached: false,
        prefixKey: null,
        lastUsedTick: 0,
        color: '#64748b',
      };
      allocated.push(victim.id);
      continue;
    }

    const victimNode = evictableLeaves[0];
    evictedNodes.push(victimNode.label);
    nextRadix = nextRadix.filter((n) => n.id !== victimNode.id);
    for (const bid of victimNode.blockIds) {
      nextBlocks[bid] = {
        id: bid,
        label: '',
        tokenCount: 0,
        refCnt: 0,
        cached: false,
        prefixKey: null,
        lastUsedTick: 0,
        color: '#64748b',
      };
      if (allocated.length < count) {
        allocated.push(bid);
      }
    }
  }

  return { allocated, evictedNodes, nextBlocks, nextRadix };
}

export function PagedRadixCacheSim() {
  const [state, setState] = useState<SimState>(() => createInitialState());
  const [highlightReqId, setHighlightReqId] = useState<string | null>(null);
  const [highlightNodeId, setHighlightNodeId] = useState<string | null>(null);
  const [customPrefix, setCustomPrefix] = useState<'sys' | 'none'>('sys');
  const [customSuffixBlocks, setCustomSuffixBlocks] = useState<number>(1);
  const [customLabel, setCustomLabel] = useState<string>('CustomQ');

  const highlightedBlockSet = useMemo(() => {
    const set = new Set<number>();
    if (highlightReqId) {
      const req = state.requests.find((r) => r.id === highlightReqId);
      req?.blockIds.forEach((id) => set.add(id));
    }
    if (highlightNodeId) {
      const node = state.radixNodes.find((n) => n.id === highlightNodeId);
      node?.blockIds.forEach((id) => set.add(id));
    }
    return set;
  }, [state.requests, state.radixNodes, highlightReqId, highlightNodeId]);

  // Action 1: Add Request sharing System Prompt (Prefix Cache Hit!)
  const handleAddSharedPrefixReq = (withFewShot: boolean) => {
    setState((prev) => {
      const nextTick = prev.tick + 1;
      const reqTag = String.fromCharCode(64 + ((prev.nextReqNum - 1) % 26) + 1);
      const reqId = `Req-${reqTag}${prev.nextReqNum > 26 ? prev.nextReqNum : ''}`;
      const color = REQ_COLORS[(prev.nextReqNum - 1) % REQ_COLORS.length];

      let nextBlocks: PhysBlock[] = prev.blocks.map((b) => ({ ...b, cowFlash: false }));
      let nextRadix = prev.radixNodes.map((n) => ({ ...n, blockIds: [...n.blockIds] }));
      let evictedCount = 0;

      // Check if sys-v1 is in Radix Tree
      let sysNode = nextRadix.find((n) => n.id === 'sys-v1');
      let hitTokens = 0;
      const usedBlockIds: number[] = [];

      if (sysNode) {
        // CACHE HIT on System Prompt!
        hitTokens += sysNode.tokens;
        sysNode = { ...sysNode, hitCount: sysNode.hitCount + 1, lastUsedTick: nextTick };
        nextRadix = nextRadix.map((n) => (n.id === 'sys-v1' ? sysNode! : n));
        for (const bid of sysNode.blockIds) {
          nextBlocks[bid] = {
            ...nextBlocks[bid],
            refCnt: nextBlocks[bid].refCnt + 1,
            lastUsedTick: nextTick,
          };
          usedBlockIds.push(bid);
        }
      } else {
        // Need to allocate 2 blocks for sys-v1
        const allocSys = allocatePhysicalBlocks(nextBlocks, nextRadix, 2);
        if (!allocSys) {
          return {
            ...prev,
            lastActionLog: 'HBM 物理块已全部被活跃请求占满 (OOM)！请先「完成最早请求」释放 RefCnt。',
          };
        }
        nextBlocks = allocSys.nextBlocks;
        nextRadix = allocSys.nextRadix;
        evictedCount += allocSys.evictedNodes.length;
        allocSys.allocated.forEach((bid, idx) => {
          nextBlocks[bid] = {
            id: bid,
            label: `Sys#${idx + 1}`,
            tokenCount: 16,
            refCnt: 1,
            cached: true,
            prefixKey: 'sys-v1',
            lastUsedTick: nextTick,
            color: '#4f46e5',
          };
          usedBlockIds.push(bid);
        });
        sysNode = {
          id: 'sys-v1',
          key: 'sys-v1',
          label: 'System Prompt (32 tok)',
          parentId: 'root',
          blockIds: allocSys.allocated,
          tokens: 32,
          hitCount: 0,
          lastUsedTick: nextTick,
        };
        nextRadix.push(sysNode);
      }

      let parentId = 'sys-v1';
      let extraPromptTokens = 16;

      if (withFewShot) {
        extraPromptTokens += 16;
        let fsNode = nextRadix.find((n) => n.id === 'sys-v1/fewshot');
        if (fsNode) {
          hitTokens += fsNode.tokens;
          fsNode = { ...fsNode, hitCount: fsNode.hitCount + 1, lastUsedTick: nextTick };
          nextRadix = nextRadix.map((n) => (n.id === 'sys-v1/fewshot' ? fsNode! : n));
          for (const bid of fsNode.blockIds) {
            nextBlocks[bid] = {
              ...nextBlocks[bid],
              refCnt: nextBlocks[bid].refCnt + 1,
              lastUsedTick: nextTick,
            };
            usedBlockIds.push(bid);
          }
        } else {
          const allocFs = allocatePhysicalBlocks(nextBlocks, nextRadix, 1, new Set(usedBlockIds));
          if (!allocFs) {
            return {
              ...prev,
              lastActionLog: '物理块不足，无法分配 Few-Shot 前缀！请先释放部分请求。',
            };
          }
          nextBlocks = allocFs.nextBlocks;
          nextRadix = allocFs.nextRadix;
          evictedCount += allocFs.evictedNodes.length;
          const bid = allocFs.allocated[0];
          nextBlocks[bid] = {
            id: bid,
            label: 'FewShot',
            tokenCount: 16,
            refCnt: 1,
            cached: true,
            prefixKey: 'sys-v1/fewshot',
            lastUsedTick: nextTick,
            color: '#7c3aed',
          };
          usedBlockIds.push(bid);
          nextRadix.push({
            id: 'sys-v1/fewshot',
            key: 'sys-v1/fewshot',
            label: 'Few-Shot 示例 (16 tok)',
            parentId: 'sys-v1',
            blockIds: [bid],
            tokens: 16,
            hitCount: 0,
            lastUsedTick: nextTick,
          });
        }
        parentId = 'sys-v1/fewshot';
      }

      // Allocate 1 block for unique User suffix + 1 partial block for Decode output
      const allocSuffix = allocatePhysicalBlocks(nextBlocks, nextRadix, 2, new Set(usedBlockIds));
      if (!allocSuffix) {
        return {
          ...prev,
          lastActionLog: 'HBM 活跃物理块耗尽！请先点击「完成最早请求」释放 RefCnt 供 LRU 复用或淘汰。',
        };
      }
      nextBlocks = allocSuffix.nextBlocks;
      nextRadix = allocSuffix.nextRadix;
      evictedCount += allocSuffix.evictedNodes.length;

      const [usrBid, genBid] = allocSuffix.allocated;
      const suffixKey = `${parentId}/usr-${prev.nextReqNum}`;
      nextBlocks[usrBid] = {
        id: usrBid,
        label: `Usr${reqTag}`,
        tokenCount: 16,
        refCnt: 1,
        cached: true,
        prefixKey: suffixKey,
        lastUsedTick: nextTick,
        color,
      };
      nextBlocks[genBid] = {
        id: genBid,
        label: `Gen${reqTag}`,
        tokenCount: 6,
        refCnt: 1,
        cached: false,
        prefixKey: null,
        lastUsedTick: nextTick,
        color,
      };
      usedBlockIds.push(usrBid, genBid);

      nextRadix.push({
        id: suffixKey,
        key: suffixKey,
        label: `User ${reqTag} (16 tok)`,
        parentId,
        blockIds: [usrBid],
        tokens: 16,
        hitCount: 0,
        lastUsedTick: nextTick,
      });

      const promptTokens = 32 + extraPromptTokens;
      const contiguousStart = findContiguousSlot(prev.requests);
      const newReq: ActiveRequest = {
        id: reqId,
        name: withFewShot ? `${reqId} (Sys+FewShot)` : `${reqId} (同 Sys 前缀)`,
        color,
        blockIds: usedBlockIds,
        promptTokens,
        generatedTokens: 6,
        cachedHitTokens: hitTokens,
        contiguousStart,
      };

      const evictNote = evictedCount > 0 ? `，并触发 LRU 淘汰 ${evictedCount} 个过期缓存节点` : '';
      return {
        ...prev,
        tick: nextTick,
        blocks: nextBlocks,
        requests: [...prev.requests, newReq],
        radixNodes: nextRadix,
        nextReqNum: prev.nextReqNum + 1,
        totalPromptTokensProcessed: prev.totalPromptTokensProcessed + promptTokens,
        totalPrefillTokensSaved: prev.totalPrefillTokensSaved + hitTokens,
        evictEvents: prev.evictEvents + evictedCount,
        lastActionLog:
          hitTokens > 0
            ? `${reqId} 命中 Radix 前缀缓存 ${hitTokens}/${promptTokens} tokens（免重复 Prefill！共享块 RefCnt +1）${evictNote}。`
            : `${reqId} 全新分配 ${usedBlockIds.length} 个物理块${evictNote}。`,
      };
    });
  };

  // Action 2: Add brand-new unshared long request (forces LRU eviction when pool is tight)
  const handleAddFreshRequest = () => {
    setState((prev) => {
      const nextTick = prev.tick + 1;
      const reqTag = String.fromCharCode(64 + ((prev.nextReqNum - 1) % 26) + 1);
      const reqId = `Req-${reqTag}`;
      const color = REQ_COLORS[(prev.nextReqNum - 1) % REQ_COLORS.length];

      const alloc = allocatePhysicalBlocks(prev.blocks, prev.radixNodes, 4);
      if (!alloc) {
        return {
          ...prev,
          lastActionLog: '无法分配 4 个新物理块：当前所有块仍被活跃请求引用 (RefCnt > 0)，请先释放部分请求！',
        };
      }

      const nextBlocks = alloc.nextBlocks;
      const nextRadix = alloc.nextRadix;
      const [b0, b1, b2, b3] = alloc.allocated;
      const nodeKey = `doc-${prev.nextReqNum}`;

      [b0, b1, b2].forEach((bid, idx) => {
        nextBlocks[bid] = {
          id: bid,
          label: `Doc${reqTag}#${idx + 1}`,
          tokenCount: 16,
          refCnt: 1,
          cached: true,
          prefixKey: nodeKey,
          lastUsedTick: nextTick,
          color,
        };
      });
      nextBlocks[b3] = {
        id: b3,
        label: `Gen${reqTag}`,
        tokenCount: 8,
        refCnt: 1,
        cached: false,
        prefixKey: null,
        lastUsedTick: nextTick,
        color,
      };

      nextRadix.push({
        id: nodeKey,
        key: nodeKey,
        label: `新文档 ${reqTag} (48 tok)`,
        parentId: 'root',
        blockIds: [b0, b1, b2],
        tokens: 48,
        hitCount: 0,
        lastUsedTick: nextTick,
      });

      const newReq: ActiveRequest = {
        id: reqId,
        name: `${reqId} (无共享新文档)`,
        color,
        blockIds: [b0, b1, b2, b3],
        promptTokens: 48,
        generatedTokens: 8,
        cachedHitTokens: 0,
        contiguousStart: findContiguousSlot(prev.requests),
      };

      return {
        ...prev,
        tick: nextTick,
        blocks: nextBlocks,
        requests: [...prev.requests, newReq],
        radixNodes: nextRadix,
        nextReqNum: prev.nextReqNum + 1,
        totalPromptTokensProcessed: prev.totalPromptTokensProcessed + 48,
        evictEvents: prev.evictEvents + alloc.evictedNodes.length,
        lastActionLog:
          alloc.evictedNodes.length > 0
            ? `${reqId} 触发 LRU 淘汰 [${alloc.evictedNodes.join(', ')}]（仅淘汰 RefCnt=0 叶子节点），并成功分配 4 个离散物理块！`
            : `${reqId} 分配了 4 个离散物理块 [${alloc.allocated.map((id) => `P${id}`).join(', ')}]。`,
      };
    });
  };

  // Action 3: Beam / Parallel Sampling Copy-on-Write (CoW) Fork!
  const handleCowFork = () => {
    setState((prev) => {
      if (prev.requests.length === 0) {
        return { ...prev, lastActionLog: '当前无活跃请求可分叉，请先发送一个请求。' };
      }
      const nextTick = prev.tick + 1;
      const source = prev.requests[0];
      const lastBlockId = source.blockIds[source.blockIds.length - 1];
      const sharedPrefixIds = source.blockIds.slice(0, -1);

      // Copy-on-Write allocates ONLY 1 new physical block for the diverging last block!
      const alloc = allocatePhysicalBlocks(prev.blocks, prev.radixNodes, 1, new Set(source.blockIds));
      if (!alloc) {
        return {
          ...prev,
          lastActionLog: 'HBM 已满，无法为 Copy-on-Write 分叉分配新块！请先完成旧请求。',
        };
      }

      const nextBlocks = alloc.nextBlocks;
      const nextRadix = alloc.nextRadix;
      const newLastBid = alloc.allocated[0];

      // Increment RefCnt on all shared blocks
      for (const bid of sharedPrefixIds) {
        nextBlocks[bid] = {
          ...nextBlocks[bid],
          refCnt: nextBlocks[bid].refCnt + 1,
          lastUsedTick: nextTick,
        };
      }

      // Copy last block contents + append divergent token (CoW!)
      const origLast = nextBlocks[lastBlockId];
      const cowTokens = Math.min(BLOCK_SIZE, origLast.tokenCount + 3);
      nextBlocks[newLastBid] = {
        id: newLastBid,
        label: `CoW-${source.id.slice(-1)}`,
        tokenCount: cowTokens,
        refCnt: 1,
        cached: false,
        prefixKey: null,
        lastUsedTick: nextTick,
        cowFlash: true,
        color: '#0284c7',
      };

      const forkId = `${source.id}-B${prev.cowEvents + 1}`;
      const forkReq: ActiveRequest = {
        id: forkId,
        name: `${forkId} (CoW 采样分叉)`,
        color: '#0284c7',
        blockIds: [...sharedPrefixIds, newLastBid],
        promptTokens: source.promptTokens,
        generatedTokens: source.generatedTokens + 3,
        cachedHitTokens: source.promptTokens,
        contiguousStart: findContiguousSlot(prev.requests),
      };

      return {
        ...prev,
        tick: nextTick,
        blocks: nextBlocks,
        requests: [...prev.requests, forkReq],
        radixNodes: nextRadix,
        cowEvents: prev.cowEvents + 1,
        evictEvents: prev.evictEvents + alloc.evictedNodes.length,
        totalPromptTokensProcessed: prev.totalPromptTokensProcessed + source.promptTokens,
        totalPrefillTokensSaved: prev.totalPrefillTokensSaved + source.promptTokens,
        lastActionLog: `CoW 分叉成功：${forkId} 与 ${source.id} 零拷贝共享前 ${sharedPrefixIds.length} 个物理块，仅在写入分歧尾块时复制 1 个新块 P${newLastBid}！`,
      };
    });
  };

  // Action 4: Finish Oldest Request (RefCnt drops to 0, cached prefix stays in Radix Tree!)
  const handleFinishOldest = () => {
    setState((prev) => {
      if (prev.requests.length === 0) {
        return { ...prev, lastActionLog: '当前没有活跃请求可完成。' };
      }
      const nextTick = prev.tick + 1;
      const [finished, ...rest] = prev.requests;
      const nextBlocks: PhysBlock[] = prev.blocks.map((b) => ({ ...b, cowFlash: false }));

      let keptInCache = 0;
      let freedGen = 0;
      for (const bid of finished.blockIds) {
        const blk = nextBlocks[bid];
        const newRef = Math.max(0, blk.refCnt - 1);
        if (newRef === 0 && !blk.cached) {
          // Non-prefix generation tail freed immediately
          nextBlocks[bid] = {
            id: bid,
            label: '',
            tokenCount: 0,
            refCnt: 0,
            cached: false,
            prefixKey: null,
            lastUsedTick: 0,
            color: '#64748b',
          };
          freedGen++;
        } else {
          nextBlocks[bid] = { ...blk, refCnt: newRef, lastUsedTick: nextTick };
          if (newRef === 0 && blk.cached) keptInCache++;
        }
      }

      return {
        ...prev,
        tick: nextTick,
        blocks: nextBlocks,
        requests: rest,
        lastActionLog: `${finished.id} 已完成！释放 ${freedGen} 个临时生成块；${keptInCache} 个前缀块 RefCnt 降至 0 但保留在 Radix LRU 缓存池中供后续复用。`,
      };
    });
  };

  // Action 5: Add Custom Request (user-specified label, prefix mode, and suffix length)
  const handleAddCustomRequest = () => {
    const cleanLabel = (customLabel.trim() || 'Custom').slice(0, 10);
    setState((prev) => {
      const nextTick = prev.tick + 1;
      const reqId = `Req-${prev.nextReqNum}`;
      const color = REQ_COLORS[(prev.nextReqNum - 1) % REQ_COLORS.length];

      let nextBlocks: PhysBlock[] = prev.blocks.map((b) => ({ ...b, cowFlash: false }));
      let nextRadix = prev.radixNodes.map((n) => ({ ...n, blockIds: [...n.blockIds] }));
      let evictedCount = 0;
      const usedBlockIds: number[] = [];
      let hitTokens = 0;
      let parentId = 'root';
      let prefixTokens = 0;

      if (customPrefix === 'sys') {
        prefixTokens = 32;
        const sysNode = nextRadix.find((n) => n.id === 'sys-v1');
        if (sysNode) {
          hitTokens = sysNode.tokens;
          nextRadix = nextRadix.map((n) =>
            n.id === 'sys-v1' ? { ...n, hitCount: n.hitCount + 1, lastUsedTick: nextTick } : n,
          );
          for (const bid of sysNode.blockIds) {
            nextBlocks[bid] = {
              ...nextBlocks[bid],
              refCnt: nextBlocks[bid].refCnt + 1,
              lastUsedTick: nextTick,
            };
            usedBlockIds.push(bid);
          }
        } else {
          const allocSys = allocatePhysicalBlocks(nextBlocks, nextRadix, 2);
          if (!allocSys) {
            return {
              ...prev,
              lastActionLog: 'HBM 活跃块已满，无法为自定义请求分配 System Prompt 块。请先完成旧请求。',
            };
          }
          nextBlocks = allocSys.nextBlocks;
          nextRadix = allocSys.nextRadix;
          evictedCount += allocSys.evictedNodes.length;
          allocSys.allocated.forEach((bid, idx) => {
            nextBlocks[bid] = {
              id: bid,
              label: `Sys#${idx + 1}`,
              tokenCount: 16,
              refCnt: 1,
              cached: true,
              prefixKey: 'sys-v1',
              lastUsedTick: nextTick,
              color: '#4f46e5',
            };
            usedBlockIds.push(bid);
          });
          nextRadix.push({
            id: 'sys-v1',
            key: 'sys-v1',
            label: 'System Prompt (32 tok)',
            parentId: 'root',
            blockIds: allocSys.allocated,
            tokens: 32,
            hitCount: 0,
            lastUsedTick: nextTick,
          });
        }
        parentId = 'sys-v1';
      }

      const needBlocks = customSuffixBlocks + 1; // suffix prompt blocks + 1 decode tail block
      const allocBody = allocatePhysicalBlocks(nextBlocks, nextRadix, needBlocks, new Set(usedBlockIds));
      if (!allocBody) {
        return {
          ...prev,
          lastActionLog: `自定义请求需要 ${needBlocks} 个新块，但活跃块已占满 HBM！请先完成最早请求释放 RefCnt。`,
        };
      }
      nextBlocks = allocBody.nextBlocks;
      nextRadix = allocBody.nextRadix;
      evictedCount += allocBody.evictedNodes.length;

      const suffixBids = allocBody.allocated.slice(0, customSuffixBlocks);
      const genBid = allocBody.allocated[customSuffixBlocks];
      const suffixKey = `${parentId}/custom-${prev.nextReqNum}`;
      const suffixTokens = customSuffixBlocks * BLOCK_SIZE;

      suffixBids.forEach((bid, idx) => {
        nextBlocks[bid] = {
          id: bid,
          label: customSuffixBlocks > 1 ? `${cleanLabel}#${idx + 1}` : cleanLabel,
          tokenCount: 16,
          refCnt: 1,
          cached: true,
          prefixKey: suffixKey,
          lastUsedTick: nextTick,
          color,
        };
        usedBlockIds.push(bid);
      });
      nextBlocks[genBid] = {
        id: genBid,
        label: `Gen-${cleanLabel.slice(0, 4)}`,
        tokenCount: 7,
        refCnt: 1,
        cached: false,
        prefixKey: null,
        lastUsedTick: nextTick,
        color,
      };
      usedBlockIds.push(genBid);

      nextRadix.push({
        id: suffixKey,
        key: suffixKey,
        label: `${cleanLabel} (${suffixTokens} tok)`,
        parentId,
        blockIds: suffixBids,
        tokens: suffixTokens,
        hitCount: 0,
        lastUsedTick: nextTick,
      });

      const totalPrompt = prefixTokens + suffixTokens;
      const newReq: ActiveRequest = {
        id: reqId,
        name: `${reqId} (${cleanLabel})`,
        color,
        blockIds: usedBlockIds,
        promptTokens: totalPrompt,
        generatedTokens: 7,
        cachedHitTokens: hitTokens,
        contiguousStart: findContiguousSlot(prev.requests),
      };

      return {
        ...prev,
        tick: nextTick,
        blocks: nextBlocks,
        requests: [...prev.requests, newReq],
        radixNodes: nextRadix,
        nextReqNum: prev.nextReqNum + 1,
        totalPromptTokensProcessed: prev.totalPromptTokensProcessed + totalPrompt,
        totalPrefillTokensSaved: prev.totalPrefillTokensSaved + hitTokens,
        evictEvents: prev.evictEvents + evictedCount,
        lastActionLog: `自定义请求 ${reqId} (${cleanLabel}, ${totalPrompt} tok) 已入池${
          hitTokens > 0 ? `，命中 Radix 前缀 ${hitTokens} tok` : ''
        }${evictedCount > 0 ? `，触发 ${evictedCount} 次 LRU 淘汰` : ''}。`,
      };
    });
  };

  // Metrics Calculation
  const metrics = useMemo(() => {
    // 1. PagedAttention HBM stats
    let activeBlocks = 0;
    let cachedLruBlocks = 0;
    let pagedUsedTokens = 0;
    let pagedAllocatedCapacity = 0;

    for (const b of state.blocks) {
      if (b.refCnt > 0) {
        activeBlocks++;
        pagedUsedTokens += b.tokenCount;
        pagedAllocatedCapacity += BLOCK_SIZE;
      } else if (b.cached) {
        cachedLruBlocks++;
      }
    }
    const freeBlocks = TOTAL_PHYS_BLOCKS - activeBlocks - cachedLruBlocks;
    const pagedInternalWastePct =
      pagedAllocatedCapacity > 0
        ? ((pagedAllocatedCapacity - pagedUsedTokens) / pagedAllocatedCapacity) * 100
        : 0;

    // 2. Contiguous Allocation stats (each active req reserves CONTIGUOUS_RESERVE_BLOCKS * BLOCK_SIZE)
    const contiguousFitReqs = state.requests.filter((r) => r.contiguousStart !== null);
    const contiguousOomCount = state.requests.length - contiguousFitReqs.length;
    const contiguousReservedTokens =
      contiguousFitReqs.length * CONTIGUOUS_RESERVE_BLOCKS * BLOCK_SIZE;
    const contiguousActualTokens = contiguousFitReqs.reduce(
      (sum, r) => sum + r.promptTokens + r.generatedTokens,
      0,
    );
    const contiguousInternalWastePct =
      contiguousReservedTokens > 0
        ? ((contiguousReservedTokens - contiguousActualTokens) / contiguousReservedTokens) * 100
        : 0;

    // 3. Prefix Cache Hit Rate & Saved FLOPs
    const hitRatePct =
      state.totalPromptTokensProcessed > 0
        ? (state.totalPrefillTokensSaved / state.totalPromptTokensProcessed) * 100
        : 0;

    return {
      activeBlocks,
      cachedLruBlocks,
      freeBlocks,
      pagedInternalWastePct,
      contiguousInternalWastePct,
      contiguousOomCount,
      hitRatePct,
    };
  }, [state]);

  // Compute SVG layout for Radix Tree
  const treeLayout = useMemo(() => {
    const childrenMap = new Map<string, RadixNode[]>();
    for (const n of state.radixNodes) {
      const p = n.parentId ?? '__none__';
      const arr = childrenMap.get(p) ?? [];
      arr.push(n);
      childrenMap.set(p, arr);
    }

    interface PlacedNode {
      node: RadixNode;
      x: number;
      y: number;
      depth: number;
      refSum: number;
    }

    const placed: PlacedNode[] = [];
    const byDepth = new Map<number, RadixNode[]>();

    const dfs = (id: string, depth: number) => {
      const node = state.radixNodes.find((n) => n.id === id);
      if (!node) return;
      const arr = byDepth.get(depth) ?? [];
      arr.push(node);
      byDepth.set(depth, arr);
      const kids = childrenMap.get(id) ?? [];
      for (const k of kids) dfs(k.id, depth + 1);
    };
    dfs('root', 0);

    const svgW = 540;
    const rowH = 66;
    const maxDepth = Math.max(...Array.from(byDepth.keys()), 0);
    const svgH = Math.max(185, (maxDepth + 1) * rowH + 20);

    for (const [depth, nodes] of byDepth.entries()) {
      const stepX = svgW / (nodes.length + 1);
      nodes.forEach((node, idx) => {
        const refSum = node.blockIds.reduce((s, bid) => s + (state.blocks[bid]?.refCnt ?? 0), 0);
        placed.push({
          node,
          x: stepX * (idx + 1),
          y: 28 + depth * rowH,
          depth,
          refSum,
        });
      });
    }

    return { placed, svgW, svgH };
  }, [state.radixNodes, state.blocks]);

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="px-5 py-4 border-b border-zinc-200 dark:border-slate-800 bg-stone-50/80 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-teal-600/10 dark:bg-teal-500/20 text-teal-600 dark:text-teal-400 flex items-center justify-center">
            <Database className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-zinc-900 dark:text-slate-100">
              PagedAttention (vLLM) + RadixAttention (SGLang) 双模沙盒
            </h3>
            <p className="text-xs text-zinc-500 dark:text-slate-400">
              直观对比连续内存碎片、虚拟页表映射、Copy-on-Write 分叉与跨请求 Radix 前缀缓存复用
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2 text-xs tabular-nums">
          <span className="px-2.5 py-1 rounded-full bg-teal-50 dark:bg-teal-950/60 text-teal-700 dark:text-teal-300 border border-teal-200/70 dark:border-teal-800/60 font-medium">
            前缀命中率 {metrics.hitRatePct.toFixed(0)}%
          </span>
          <span className="px-2.5 py-1 rounded-full bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border border-indigo-200/70 dark:border-indigo-800/60 font-medium">
            已省 Prefill {state.totalPrefillTokensSaved} tok
          </span>
        </div>
      </div>

      {/* Interactive Action Bar */}
      <div className="px-5 py-3 border-b border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => handleAddSharedPrefixReq(false)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-indigo-600 hover:bg-indigo-700 text-white transition-colors"
        >
          <Plus className="w-3.5 h-3.5" />
          同 System Prompt 请求
        </button>
        <button
          type="button"
          onClick={() => handleAddSharedPrefixReq(true)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-teal-600 hover:bg-teal-700 text-white transition-colors"
        >
          <Sparkles className="w-3.5 h-3.5" />
          Sys + Few-Shot 请求
        </button>
        <button
          type="button"
          onClick={handleCowFork}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-sky-300 dark:border-sky-700 bg-sky-50 dark:bg-sky-950/50 text-sky-700 dark:text-sky-300 hover:bg-sky-100 dark:hover:bg-sky-900/50 transition-colors"
        >
          <GitFork className="w-3.5 h-3.5" />
          CoW 并行采样分叉
        </button>
        <button
          type="button"
          onClick={handleAddFreshRequest}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-zinc-200 dark:border-slate-700 text-zinc-700 dark:text-slate-200 hover:bg-zinc-50 dark:hover:bg-slate-800 transition-colors"
        >
          <Layers className="w-3.5 h-3.5" />
          无共享新文档 (测 LRU)
        </button>
        <button
          type="button"
          onClick={handleFinishOldest}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 hover:bg-amber-100 dark:hover:bg-amber-900/40 transition-colors"
        >
          <Trash2 className="w-3.5 h-3.5" />
          完成最早请求 (降 RefCnt)
        </button>
        <button
          type="button"
          onClick={() => {
            setHighlightReqId(null);
            setHighlightNodeId(null);
            setState(createInitialState());
          }}
          className="ml-auto inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium text-zinc-500 dark:text-slate-400 hover:text-zinc-900 dark:hover:text-slate-100 border border-zinc-200 dark:border-slate-700 transition-colors"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          重置
        </button>
      </div>

      {/* Custom Request Inline Creator */}
      <div className="px-5 py-2 border-b border-zinc-200 dark:border-slate-800 bg-stone-50/40 dark:bg-slate-950/30 flex flex-wrap items-center gap-2 text-xs">
        <span className="text-[11px] font-medium text-zinc-500 dark:text-slate-400">自定义请求:</span>
        <input
          type="text"
          value={customLabel}
          onChange={(e) => setCustomLabel(e.target.value)}
          maxLength={10}
          placeholder="标签"
          aria-label="自定义请求名称"
          className="w-24 px-2 py-1 rounded-md border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-zinc-800 dark:text-slate-200 font-mono text-[11px]"
        />
        <select
          value={customPrefix}
          onChange={(e) => setCustomPrefix(e.target.value as 'sys' | 'none')}
          aria-label="自定义请求前缀模式"
          className="px-2 py-1 rounded-md border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-zinc-800 dark:text-slate-200 text-[11px]"
        >
          <option value="sys">复用 System Prompt (32t)</option>
          <option value="none">无共享前缀</option>
        </select>
        <select
          value={customSuffixBlocks}
          onChange={(e) => setCustomSuffixBlocks(Number(e.target.value))}
          aria-label="自定义请求长度"
          className="px-2 py-1 rounded-md border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-zinc-800 dark:text-slate-200 text-[11px] font-mono"
        >
          <option value={1}>+16 tok (1 块)</option>
          <option value={2}>+32 tok (2 块)</option>
          <option value={3}>+48 tok (3 块)</option>
        </select>
        <button
          type="button"
          onClick={handleAddCustomRequest}
          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-medium bg-zinc-800 dark:bg-slate-700 hover:bg-zinc-900 dark:hover:bg-slate-600 text-white transition-colors"
        >
          <Plus className="w-3 h-3" />
          注入自定义请求
        </button>
      </div>

      {/* Live Action Log Banner */}
      <div className="px-5 py-2 bg-stone-50 dark:bg-slate-950/70 border-b border-zinc-200 dark:border-slate-800 flex items-center gap-2 text-xs text-zinc-700 dark:text-slate-300">
        <CheckCircle2 className="w-3.5 h-3.5 text-teal-600 dark:text-teal-400 shrink-0" />
        <span>{state.lastActionLog}</span>
      </div>

      <div className="p-5 space-y-5">
        {/* KPI Strip */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 tabular-nums">
          <div className="rounded-xl border border-rose-200/80 dark:border-rose-900/60 bg-rose-50/40 dark:bg-rose-950/20 p-3">
            <div className="text-[11px] text-rose-700 dark:text-rose-300 font-medium">
              传统连续分配浪费率
            </div>
            <div className="mt-1 text-lg font-bold font-mono text-rose-600 dark:text-rose-400">
              {metrics.contiguousInternalWastePct.toFixed(1)}%
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-slate-400">
              {metrics.contiguousOomCount > 0
                ? `${metrics.contiguousOomCount} 个请求因无连续空间 OOM！`
                : `每请求预留 ${CONTIGUOUS_RESERVE_BLOCKS * BLOCK_SIZE} tok 固定槽`}
            </div>
          </div>

          <div className="rounded-xl border border-emerald-200/80 dark:border-emerald-900/60 bg-emerald-50/40 dark:bg-emerald-950/20 p-3">
            <div className="text-[11px] text-emerald-700 dark:text-emerald-300 font-medium">
              PagedAttention 碎片率
            </div>
            <div className="mt-1 text-lg font-bold font-mono text-emerald-600 dark:text-emerald-400">
              {metrics.pagedInternalWastePct.toFixed(1)}%
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-slate-400">
              仅尾块存在 &lt; {BLOCK_SIZE} tok 内部碎片
            </div>
          </div>

          <div className="rounded-xl border border-indigo-200/80 dark:border-indigo-900/60 bg-indigo-50/40 dark:bg-indigo-950/20 p-3">
            <div className="text-[11px] text-indigo-700 dark:text-indigo-300 font-medium">
              HBM 物理块池 (共 {TOTAL_PHYS_BLOCKS} 块)
            </div>
            <div className="mt-1 text-lg font-bold font-mono text-indigo-600 dark:text-indigo-400">
              {metrics.activeBlocks} 活跃 / {metrics.cachedLruBlocks} LRU
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-slate-400">
              空闲 {metrics.freeBlocks} 块 · CoW {state.cowEvents} 次 · 淘汰 {state.evictEvents} 次
            </div>
          </div>

          <div className="rounded-xl border border-teal-200/80 dark:border-teal-900/60 bg-teal-50/40 dark:bg-teal-950/20 p-3">
            <div className="text-[11px] text-teal-700 dark:text-teal-300 font-medium">
              Radix 省下 Prefill 计算量
            </div>
            <div className="mt-1 text-lg font-bold font-mono text-teal-600 dark:text-teal-400">
              {metrics.hitRatePct.toFixed(1)}%
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-slate-400">
              命中 {state.totalPrefillTokensSaved} / {state.totalPromptTokensProcessed} prompt tok
            </div>
          </div>
        </div>

        {/* Section A: Traditional Contiguous Allocation Strip */}
        <div className="rounded-xl border border-zinc-200 dark:border-slate-800 p-3.5 bg-stone-50/50 dark:bg-slate-950/40">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <span className="text-xs font-semibold text-zinc-800 dark:text-slate-200">
              A. 传统连续显存预分配（Contiguous KV Allocation，每请求按 max_seq_len 预留 {CONTIGUOUS_RESERVE_BLOCKS} 块）
            </span>
            <span className="text-[11px] text-zinc-500 dark:text-slate-400">
              无法跨请求共享前缀，提前预留未生成的 Output 空间造成严重内部碎片
            </span>
          </div>
          <div className="grid grid-cols-12 sm:grid-cols-[repeat(24,minmax(0,1fr))] gap-1">
            {Array.from({ length: TOTAL_PHYS_BLOCKS }).map((_, slotIdx) => {
              const owner = state.requests.find(
                (r) =>
                  r.contiguousStart !== null &&
                  slotIdx >= r.contiguousStart &&
                  slotIdx < r.contiguousStart + CONTIGUOUS_RESERVE_BLOCKS,
              );
              if (!owner) {
                return (
                  <div
                    key={slotIdx}
                    className="h-7 rounded-sm border border-dashed border-zinc-300 dark:border-slate-700 bg-zinc-100/70 dark:bg-slate-900 flex items-center justify-center text-[9px] font-mono text-zinc-400"
                    title={`槽位 ${slotIdx}: 空闲`}
                  >
                    {slotIdx}
                  </div>
                );
              }
              const localOffset = slotIdx - owner.contiguousStart!;
              const usedBlocksForOwner = Math.ceil(
                (owner.promptTokens + owner.generatedTokens) / BLOCK_SIZE,
              );
              const isActuallyUsed = localOffset < usedBlocksForOwner;
              return (
                <div
                  key={slotIdx}
                  className={`h-7 rounded-sm flex items-center justify-center text-[9px] font-mono font-semibold transition-all ${
                    isActuallyUsed
                      ? 'text-white shadow-sm'
                      : 'border border-amber-400/80 dark:border-amber-600/80 bg-amber-100/80 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300'
                  }`}
                  style={isActuallyUsed ? { backgroundColor: owner.color } : undefined}
                  title={
                    isActuallyUsed
                      ? `${owner.id} 实际使用块`
                      : `${owner.id} 预留但空闲的内部碎片 (Internal Fragmentation)`
                  }
                >
                  {isActuallyUsed ? owner.id.replace('Req-', '') : '废'}
                </div>
              );
            })}
          </div>
          {metrics.contiguousOomCount > 0 && (
            <p className="mt-2 text-[11px] font-medium text-rose-600 dark:text-rose-400">
              ⚠ 传统连续显存池最多仅容纳 {Math.floor(TOTAL_PHYS_BLOCKS / CONTIGUOUS_RESERVE_BLOCKS)} 个并发请求，当前已有 {metrics.contiguousOomCount} 个请求 OOM 排队；而下方 PagedAttention 仍游刃有余！
            </p>
          )}
        </div>

        {/* Section B & C: Two-Column Grid — Physical HBM Pool + Logical Block Table & Radix Tree */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          {/* Physical KV HBM Pool + Logical Block Table */}
          <div className="xl:col-span-7 space-y-4">
            {/* Physical HBM Grid */}
            <div className="rounded-xl border border-zinc-200 dark:border-slate-800 p-3.5 bg-white dark:bg-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                <span className="text-xs font-semibold text-zinc-900 dark:text-slate-100">
                  B. PagedAttention 物理 KV HBM 显存池（{TOTAL_PHYS_BLOCKS} 块 × {BLOCK_SIZE} tok）
                </span>
                <div className="flex items-center gap-2.5 text-[10px] text-zinc-500 dark:text-slate-400">
                  <span className="inline-flex items-center gap-1">
                    <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500 inline-block" />
                    Ref≥2 共享
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="w-2.5 h-2.5 rounded-sm border border-dashed border-teal-500 bg-teal-500/20 inline-block" />
                    Ref=0 LRU缓存
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-4 sm:grid-cols-6 gap-2 tabular-nums">
                {state.blocks.map((blk) => {
                  const isHighlighted = highlightedBlockSet.has(blk.id);
                  const isShared = blk.refCnt >= 2;
                  const isCachedIdle = blk.refCnt === 0 && blk.cached;
                  const isActive = blk.refCnt > 0;
                  const fillPct = (blk.tokenCount / BLOCK_SIZE) * 100;

                  return (
                    <div
                      key={blk.id}
                      className={`relative rounded-lg p-2 border transition-all ${
                        isHighlighted
                          ? 'ring-2 ring-indigo-500 dark:ring-cyan-400 scale-[1.03] z-10'
                          : ''
                      } ${
                        blk.cowFlash
                          ? 'border-sky-500 bg-sky-50 dark:bg-sky-950/50'
                          : isShared
                            ? 'border-emerald-400 dark:border-emerald-600 bg-emerald-50/70 dark:bg-emerald-950/40'
                            : isActive
                              ? 'border-indigo-300/80 dark:border-indigo-700/70 bg-indigo-50/40 dark:bg-indigo-950/30'
                              : isCachedIdle
                                ? 'border-dashed border-teal-400 dark:border-teal-600 bg-teal-50/40 dark:bg-teal-950/25'
                                : 'border-zinc-200 dark:border-slate-800 bg-zinc-50/60 dark:bg-slate-950/50'
                      }`}
                    >
                      <div className="flex items-center justify-between text-[10px] font-mono">
                        <span className="font-bold text-zinc-700 dark:text-slate-200">P{blk.id}</span>
                        {isActive ? (
                          <span
                            className={`px-1 rounded text-[9px] font-semibold ${
                              isShared
                                ? 'bg-emerald-600 text-white'
                                : 'bg-indigo-600/90 text-white'
                            }`}
                          >
                            R:{blk.refCnt}
                          </span>
                        ) : isCachedIdle ? (
                          <span className="px-1 rounded text-[9px] font-semibold bg-teal-600/20 text-teal-700 dark:text-teal-300">
                            LRU
                          </span>
                        ) : (
                          <span className="text-[9px] text-zinc-400">空</span>
                        )}
                      </div>

                      <div className="mt-1 text-[10px] font-medium truncate text-zinc-800 dark:text-slate-200">
                        {blk.label || '—'}
                      </div>

                      {/* Token fill bar */}
                      <div className="mt-1.5 h-1.5 w-full rounded-full bg-zinc-200 dark:bg-slate-800 overflow-hidden">
                        <div
                          className="h-full rounded-full transition-all"
                          style={{
                            width: `${fillPct}%`,
                            backgroundColor: isCachedIdle ? '#14b8a6' : blk.color,
                          }}
                        />
                      </div>
                      <div className="mt-0.5 flex items-center justify-between text-[9px] font-mono text-zinc-500 dark:text-slate-400">
                        <span>{blk.tokenCount}/{BLOCK_SIZE}</span>
                        {blk.cowFlash && (
                          <span className="text-sky-600 dark:text-sky-400 font-bold">CoW!</span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Logical-to-Physical Block Table */}
            <div className="rounded-xl border border-zinc-200 dark:border-slate-800 p-3.5 bg-white dark:bg-slate-900">
              <div className="text-xs font-semibold text-zinc-900 dark:text-slate-100 mb-2">
                逻辑块表 (Block Table · 悬停高亮物理块映射)
              </div>
              {state.requests.length === 0 ? (
                <div className="text-xs text-zinc-400 py-3 text-center">
                  当前无活跃请求（缓存前缀仍安全保留在右侧 Radix Tree 中）
                </div>
              ) : (
                <div className="space-y-1.5">
                  {state.requests.map((req) => (
                    <div
                      key={req.id}
                      onMouseEnter={() => setHighlightReqId(req.id)}
                      onMouseLeave={() => setHighlightReqId(null)}
                      className={`flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border text-xs transition-colors cursor-pointer ${
                        highlightReqId === req.id
                          ? 'border-indigo-400 dark:border-cyan-500 bg-indigo-50/50 dark:bg-indigo-950/30'
                          : 'border-zinc-200/80 dark:border-slate-800 bg-stone-50/50 dark:bg-slate-950/40'
                      }`}
                    >
                      <div className="flex items-center gap-2">
                        <span
                          className="w-2.5 h-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: req.color }}
                        />
                        <span className="font-mono font-semibold text-zinc-800 dark:text-slate-200">
                          {req.name}
                        </span>
                        {req.cachedHitTokens > 0 && (
                          <span className="px-1.5 py-0.5 rounded bg-teal-100 dark:bg-teal-950 text-teal-700 dark:text-teal-300 text-[10px] font-mono">
                            命中 {req.cachedHitTokens}t
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-1 font-mono text-[11px]">
                        {req.blockIds.map((bid, logicalIdx) => {
                          const isShared = (state.blocks[bid]?.refCnt ?? 0) >= 2;
                          return (
                            <span
                              key={`${req.id}-${logicalIdx}`}
                              className={`px-1.5 py-0.5 rounded border ${
                                isShared
                                  ? 'border-emerald-400 dark:border-emerald-600 bg-emerald-50 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-300 font-semibold'
                                  : 'border-zinc-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-zinc-700 dark:text-slate-300'
                              }`}
                            >
                              L{logicalIdx}→P{bid}
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Section C: RadixAttention Prefix Tree SVG */}
          <div className="xl:col-span-5 rounded-xl border border-zinc-200 dark:border-slate-800 p-3.5 bg-white dark:bg-slate-900 flex flex-col">
            <div className="flex items-center justify-between gap-2 mb-2">
              <span className="text-xs font-semibold text-zinc-900 dark:text-slate-100">
                C. RadixAttention 前缀树 (SGLang RadixTree)
              </span>
              <span className="text-[10px] text-zinc-500 dark:text-slate-400">
                悬停节点高亮对应物理块
              </span>
            </div>

            <div className="flex-1 rounded-lg bg-stone-50/70 dark:bg-slate-950/60 border border-zinc-100 dark:border-slate-800/80 p-2 overflow-x-auto flex items-center justify-center">
              <svg
                viewBox={`0 0 ${treeLayout.svgW} ${treeLayout.svgH}`}
                className="w-full min-w-[320px] h-auto select-none"
                role="img"
                aria-label="RadixAttention Prefix Tree"
              >
                {/* Edges */}
                {treeLayout.placed.map((p) => {
                  if (!p.node.parentId) return null;
                  const parent = treeLayout.placed.find((item) => item.node.id === p.node.parentId);
                  if (!parent) return null;
                  const isCachedOnly = p.refSum === 0;
                  return (
                    <line
                      key={`edge-${p.node.id}`}
                      x1={parent.x}
                      y1={parent.y + 18}
                      x2={p.x}
                      y2={p.y - 18}
                      stroke={isCachedOnly ? '#14b8a6' : '#6366f1'}
                      strokeWidth={isCachedOnly ? 1.5 : 2}
                      strokeDasharray={isCachedOnly ? '4 3' : undefined}
                      strokeOpacity={0.75}
                    />
                  );
                })}

                {/* Nodes */}
                {treeLayout.placed.map((p) => {
                  const isRoot = p.node.id === 'root';
                  const isCachedOnly = !isRoot && p.refSum === 0;
                  const isShared = !isRoot && p.node.blockIds.some((b) => (state.blocks[b]?.refCnt ?? 0) >= 2);
                  const isHover = highlightNodeId === p.node.id;
                  const boxW = isRoot ? 66 : 132;
                  const boxH = isRoot ? 26 : 38;

                  return (
                    <g
                      key={p.node.id}
                      onMouseEnter={() => !isRoot && setHighlightNodeId(p.node.id)}
                      onMouseLeave={() => setHighlightNodeId(null)}
                      className={isRoot ? '' : 'cursor-pointer'}
                    >
                      <rect
                        x={p.x - boxW / 2}
                        y={p.y - boxH / 2}
                        width={boxW}
                        height={boxH}
                        rx={8}
                        className={
                          isRoot
                            ? 'fill-zinc-800 dark:fill-slate-700'
                            : isShared
                              ? 'fill-emerald-50 dark:fill-emerald-950/90'
                              : isCachedOnly
                                ? 'fill-teal-50/80 dark:fill-teal-950/70'
                                : 'fill-indigo-50 dark:fill-indigo-950/80'
                        }
                        stroke={
                          isHover
                            ? '#06b6d4'
                            : isRoot
                              ? '#52525b'
                              : isShared
                                ? '#10b981'
                                : isCachedOnly
                                  ? '#14b8a6'
                                  : '#6366f1'
                        }
                        strokeWidth={isHover ? 2.4 : 1.4}
                        strokeDasharray={isCachedOnly ? '4 2' : undefined}
                      />
                      <text
                        x={p.x}
                        y={isRoot ? p.y + 3.5 : p.y - 3}
                        textAnchor="middle"
                        className={`text-[10px] font-semibold ${
                          isRoot ? 'fill-white font-mono' : 'fill-zinc-900 dark:fill-slate-100'
                        }`}
                      >
                        {p.node.label}
                      </text>
                      {!isRoot && (
                        <text
                          x={p.x}
                          y={p.y + 11}
                          textAnchor="middle"
                          className="text-[9px] font-mono fill-zinc-500 dark:fill-slate-400"
                        >
                          [{p.node.blockIds.map((b) => `P${b}`).join(',')}] ·{' '}
                          {isCachedOnly ? 'LRU(R=0)' : `Hit:${p.node.hitCount}`}
                        </text>
                      )}
                    </g>
                  );
                })}
              </svg>
            </div>

            <div className="mt-2.5 text-[11px] text-zinc-500 dark:text-slate-400 leading-relaxed">
              <strong>核心机制：</strong>
              当请求结束时，SGLang 不立即销毁 KV Cache，而是让节点保留在 Radix Tree 中（虚线框 <code className="font-mono">Ref=0</code>）；新请求到达按最长前缀匹配直接复用，仅在显存不足时按 LRU 从叶子节点逐级淘汰。
            </div>
          </div>
        </div>

        {/* Hands-on Experiment Suggestions */}
        <div className="rounded-xl border border-teal-200/70 dark:border-teal-900/60 bg-teal-50/50 dark:bg-teal-950/30 p-3.5">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-teal-800 dark:text-teal-300 mb-1.5">
            <Lightbulb className="w-3.5 h-3.5" />
            动手实验建议
          </div>
          <ul className="text-xs text-teal-950/80 dark:text-slate-300 space-y-1 list-disc list-inside leading-relaxed">
            <li>
              <strong>观察零拷贝前缀命中：</strong>
              连续点击 2 次「同 System Prompt 请求」和 1 次「Sys + Few-Shot 请求」，查看 <code className="font-mono">P2, P7</code> 物理块的引用计数 <code className="font-mono">R:1 → R:4</code> 跃升，以及顶部「传统连续分配」很快触发 OOM！
            </li>
            <li>
              <strong>体验 Copy-on-Write (CoW)：</strong>
              点击「CoW 并行采样分叉」，观察分叉出的 Beam 共享全部历史块，仅对发生分歧的最后一个物理块执行单块拷贝（标蓝 <code className="font-mono">CoW!</code>）。
            </li>
            <li>
              <strong>验证 Radix LRU 跨生命周期复用与淘汰：</strong>
              先点「完成最早请求」让所有活跃请求结束（前缀块变为虚线 <code className="font-mono">LRU</code>），此时再点「同 System Prompt 请求」依然 100% 命中缓存；连续点「无共享新文档」直至满池，观察 LRU 精准淘汰最久未用叶子节点！
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}
