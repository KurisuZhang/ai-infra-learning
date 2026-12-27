import type { ModuleDef } from '../../types/curriculum';

export const MOD3: ModuleDef = {
  id: 'mod3',
  number: '03',
  title: '分布式并行与高速互联网络',
  subtitle: 'NVLink 超节点与 RDMA 集合通信 · TP/SP/CP 模型内切分 · 1F1B/DualPipe 与 ZeRO/FSDP2 5D 规划',
  estimatedHours: 7,
  accent: 'teal',
  description:
    '从物理互联带宽边界出发，掌握集群扩展的数学基石：精确推导集合通信 `algbw`/`busbw` 与 Ring/Tree 算法，吃透 Megatron TP+SP 与 RingAttention 模型内切分，并建立 5D 并行（DP/FSDP2 × TP+SP × PP × CP × EP）全局规划能力。',
  lessons: [
    // =========================================================================
    // Lesson 3.1: NVLink Supernodes, RDMA & Collective Primitives
    // =========================================================================
    {
      id: 'mod3-interconnect-collectives',
      moduleId: 'mod3',
      number: '3.1',
      title: 'NVLink 超节点、RDMA 网络与集合通信原语',
      subtitle: '读懂机内 NVLink 与跨机 RDMA 的十倍带宽悬崖，精确推导 Ring/Tree 与 `algbw`/`busbw`',
      readingMinutes: 16,
      difficulty: '进阶',
      tags: ['NVLink & NVSwitch', 'InfiniBand / RoCE', 'AllReduce / AllToAll', 'Ring vs Tree', 'algbw vs busbw'],
      summary:
        '分布式训练与推理的一切并行策略，归根结底都是在迁就物理互联拓扑的带宽分层。本课剖析现代 GPU 集群的三层物理互联架构，建立五大集合通信原语（AllReduce、AllGather、ReduceScatter、AllToAll、Broadcast）的字节账本，并掌握 NCCL 基准测试中 `algbw` 与 `busbw` 的标准换算公式。',
      oldVsNew: {
        oldTitle: '旧式多卡认知：把多卡集群当成统一平坦总线，只用基础 DDP AllReduce 同步梯度',
        oldDesc:
          '忽视机内 NVLink 与跨机以太网/IB 之间高达 10×–20× 的带宽落差，对通信算法带宽与物理总线带宽混淆不清。',
        newTitle: '2025–2026 超节点拓扑观：严格按互联层级匹配通信原语（NVLink 承高频，RDMA 承低频）',
        newDesc:
          'Hopper NVLink 4.0（900 GB/s）与 Blackwell NVL72 超节点（单卡 1800 GB/s、72 卡统一域）承载高频 TP/EP，跨机 GPUDirect RDMA（400–800 Gbps/NIC）承载 FSDP2/PP/CP。',
        whyChanged:
          '当单卡算力逼近 2–4.5 PFLOPS 时，一次未隐藏的跨机同步就能让上百张 GPU 集体空转；只有把通信体积与物理链路带宽精准对齐，才能维持 >50% 的集群 MFU。',
      },
      sections: [
        {
          id: 'interconnect-hierarchy',
          heading: '三层物理互联鸿沟：PCIe、NVLink 超节点与 GPUDirect RDMA',
          paragraphs: [
            '从单卡走到百卡、万卡集群，你会立刻撞上三层陡峭的**带宽悬崖**（数字均为单卡双向聚合带宽）：',
            '1) **机内无 NVLink 互联（PCIe Gen5 x16）**：双向带宽约 $128\\text{ GB/s}$（单向 $64\\text{ GB/s}$），且跨 NUMA/CPU Root Complex 时延迟抖动明显，仅适合低频通信或中小型多卡部署（例如两张工作站级 RTX PRO 6000 通过 PCIe Gen5 跑 FSDP2/PP）；',
            '2) **机内 NVLink / NVSwitch 超节点（Scale-Up 域）**：A100 NVLink 3.0 双向 $600\\text{ GB/s}$；H100 NVLink 4.0 双向 **$900\\text{ GB/s}$**（单节点 8 卡全互联）；Blackwell NVLink 5.0 更是推至双向 **$1800\\text{ GB/s}$**，而 **GB200 NVL72** 通过机架级 NVSwitch 将 72 颗 GPU 融合成单个超高带宽 Scale-Up 超节点域！',
            '3) **跨机数据中心网络（Scale-Out 域，RDMA over InfiniBand / RoCEv2）**：每张 GPU 通常配 1 张 400Gbps（NDR，单向 $50\\text{ GB/s}$）或 800Gbps（XDR，单向 $100\\text{ GB/s}$）网卡，依托 **GPUDirect RDMA** 让网卡直接读写远端 GPU 显存，彻底绕过主机 CPU 与内存拷贝。即便如此，单卡跨机带宽依然比机内 NVLink 慢一个数量级——**这正是「TP 限制在 Scale-Up 域内，DP/PP/CP 放在 Scale-Out 域」的铁律来源！**',
          ],
          callout: {
            type: 'quant',
            title: '一眼记住的通信延迟直觉：单卡显存 vs NVLink vs RDMA',
            body: '在 H100 节点上，芯片内 HBM3 带宽 $3350\\text{ GB/s}$ → 机内 NVLink 单向 $450\\text{ GB/s}$（慢 ~7.4×）→ 跨机 400Gb IB 单向 $50\\text{ GB/s}$（再慢 9×，相对 HBM 慢 **67×**！）。跨过每一层边界，通信成本都会跳升近一个数量级。',
          },
        },
        {
          id: 'collective-primitives',
          heading: '五大集合通信原语与它们在大模型中的精准角色',
          paragraphs: [
            '现代分布式训练与推理（NCCL / DeepEP）并非使用杂乱的点对点 `send/recv`，而是高度抽象为五种标准集合通信原语（设通信组有 $N$ 张卡，张量总大小为 $M$ 字节）：',
            '- **AllGather (AG)**：每张卡初始持有 $M/N$ 的独有切片，通信后每张卡获得完整 $M$ 字节拼接结果。典型用途：FSDP/ZeRO-3 前反向即时聚合并还原整层权重、Sequence Parallelism 离开 Norm 层前恢复完整序列。',
            '- **ReduceScatter (RS)**：每张卡初始持有完整 $M$ 字节局部张量，通信后按位求和并切分，每张卡仅保留属于自己的 $M/N$ 归约切片。典型用途：FSDP/ZeRO-2 反向梯度归约分片、Sequence Parallelism 离开 TP 线性层时切分激活。',
            '- **AllReduce (AR)**：每张卡初始持有 $M$ 字节，通信后每张卡都获得全部 $N$ 张卡按位求和后的完整 $M$ 字节。**核心恒等式：$\\text{AllReduce} \\equiv \\text{ReduceScatter} + \\text{AllGather}$**！典型用途：DDP 梯度同步、经典 Megatron TP 层输出汇总。',
            '- **AllToAll (A2A)**：每张卡将本地数据切成 $N$ 份，分别发给对应的第 $0, \\dots, N-1$ 号卡，实现全局转置重排。典型用途：**MoE Expert Parallelism (EP)** 的 Token 路由分发（Dispatch）与回收（Combine），以及 DeepSeek `DeepEP` 的核心优化对象。',
            '- **Broadcast / P2P Send-Recv**：Broadcast 将单卡数据广播至全组（如初始化同步）；点对点 Send/Recv 则是流水线并行（PP）与 RingAttention 的核心载体。',
          ],
        },
        {
          id: 'ring-vs-tree-busbw',
          heading: 'Ring vs Tree 算法，以及 NCCL algbw 与 busbw 精确推导',
          paragraphs: [
            '理解 **Ring AllReduce** 是分布式系统面试与工程建模的必考题：把 $N$ 张卡连成逻辑环，将 $M$ 字节张量切成 $N$ 块（每块 $M/N$）。第一阶段 **Ring ReduceScatter** 经过 $N-1$ 步，每步每卡只发 1 块并累加收到块，单卡发送总量恰好为 $\\frac{N-1}{N} M$；第二阶段 **Ring AllGather** 再经 $N-1$ 步将完整块传遍全环，单卡再发送 $\\frac{N-1}{N} M$。合计总发送量 $2\\frac{N-1}{N} M$ **几乎与卡数 $N$ 无关（带宽最优！）**。',
            '但 Ring 算法有一个致命弱点：总跳数（Latency Steps）为 $2(N-1)$，当集群扩至 $N=256$ 且消息很小时（如小 Batch 推理的 TP AllReduce 仅几百 KB），单跳微秒级延迟乘以 510 步会把通信拖垮！此时 NCCL 会自动切换至 **Double-Binary Tree** 或 **NVLS（NVLink SHARP 交换机内归约）**，将延迟步数从 $O(N)$ 压低到 $O(\\log N)$ 乃至 $O(1)$！',
            '在阅读 `nccl-tests` 或 `lab3_3` 报告时，切记区分两个核心指标：**算法带宽 `algbw`**（简单等于张量体积除以耗时 $S / t$）与**总线带宽 `busbw`**（换算为每张卡物理链路真实承载的发送带宽）。只有 `busbw` 可以直接拿去和硬件单向物理带宽上限（如 H100 NVLink $450\\text{ GB/s}$）做效率对比！',
          ],
          formula: {
            latex: '\\text{algbw} = \\frac{S}{t}, \\qquad \\text{busbw}_{\\text{AllReduce}} = \\text{algbw} \\cdot \\frac{2(N-1)}{N}, \\qquad \\text{busbw}_{\\text{AG / RS / A2A}} = \\text{algbw} \\cdot \\frac{N-1}{N}',
            caption: 'NCCL 标准 `algbw` 与 `busbw` 换算公式：由于 AllReduce 底层包含 RS+AG 两轮环传递，其系数为 $\\frac{2(N-1)}{N}$。',
          },
          table: {
            headers: ['集合通信原语', '单卡实际发送字节', 'NCCL `busbw / algbw` 因子', 'LLM 核心应用场景'],
            rows: [
              ['AllReduce', '$2\\frac{N-1}{N} S$', '$\\frac{2(N-1)}{N}$ (大 $N \\to 2.0$)', 'DDP 梯度同步、经典 Megatron TP 激活汇总'],
              ['AllGather', '$\\frac{N-1}{N} S$', '$\\frac{N-1}{N}$ (大 $N \\to 1.0$)', 'FSDP2/ZeRO-3 权重聚合、SP 激活收集'],
              ['ReduceScatter', '$\\frac{N-1}{N} S$', '$\\frac{N-1}{N}$ (大 $N \\to 1.0$)', 'FSDP2/ZeRO-2 梯度归约分片、SP 输出切分'],
              ['AllToAll', '$\\frac{N-1}{N} S$', '$\\frac{N-1}{N}$ (大 $N \\to 1.0$)', 'MoE Expert Parallelism (EP) Token 分发与回收'],
              ['P2P Send / Recv', '$S$（点对点单跳）', '$1.0$', '流水线并行（PP）激活/梯度传递、CP RingAttention'],
            ],
          },
        },
        {
          id: 'nccl-bench-code',
          heading: '标准 algbw / busbw 集合通信基准测量代码',
          paragraphs: [
            '下面展示了 `lab3_3_nccl_collectives_gpu.py` 中遵循官方 `nccl-tests` 规范的带宽测算片段，支持在 Mac 本地用 `--local-mp 2` 启动多进程 Gloo 验证公式，或在多卡 Linux GPU 服务器上直接用 `torchrun` 跑满 NCCL：',
          ],
          code: {
            lang: 'python',
            filename: 'collective_busbw_bench.py',
            caption: '按 `nccl-tests` 标准公式测量 AllReduce / AllGather / ReduceScatter / AllToAll 带宽',
            content: `import time
import torch
import torch.distributed as dist

def bench_allreduce(tensor_mb: float, iters: int = 20):
    world_size = dist.get_world_size()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_elems = int((tensor_mb * 1024 * 1024) // 4)
    buf = torch.ones(num_elems, dtype=torch.float32, device=device)

    for _ in range(5):                                    # Warmup
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
    if device.type == "cuda":
        torch.cuda.synchronize()
    avg_sec = (time.perf_counter() - t0) / iters

    size_gb = (buf.numel() * buf.element_size()) / 1e9
    algbw = size_gb / avg_sec                             # 算法带宽 GB/s
    busbw = algbw * (2.0 * (world_size - 1) / world_size) # 物理总线等价带宽 GB/s
    return avg_sec * 1e3, algbw, busbw`,
          },
        },
      ],
      labs: [
        {
          tier: 'gpu96',
          runtimeTier: 'rtx_pro_6000',
          title: 'NB 3.3: 多卡 NCCL 集合通信带宽压测（AllReduce / AllToAll / BusBW）',
          notebookPath: 'labs/notebooks/03_3_nccl_collectives_rtx6000.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_3_nccl_collectives_rtx6000.ipynb',
          filePath: 'labs/03_distributed/lab3_3_nccl_collectives_gpu.py',
          command:
            'labs/.venv/bin/python labs/03_distributed/lab3_3_nccl_collectives_gpu.py --local-mp 2 --sizes-mb 1 8',
          goal: '通过独立子进程拉起多进程 `torch.distributed` 实测 `AllReduce`、`AllGather`、`ReduceScatter` 与 `AllToAll` 的 `algbw`/`busbw`，并对照 Hockney $\\alpha$-$\\beta$ 模型绘制 NVLink 5/4、PCIe Gen5 与 IB NDR 物理总线带宽曲线。',
          expectedSignal:
            '在多卡服务器实测真实 NCCL `busbw` 爬坡曲线；本地单卡/Mac 自动运行 2-rank Gloo 通信压测并输出 4 联互联带宽对比图，6 项 `assert` 全绿！',
          keyHighlights: [
            '严格遵循 NVIDIA `nccl-tests` 标准换算 `busbw`（AllReduce $2(N-1)/N$ vs AG/RS/A2A $(N-1)/N$）',
            '子进程驱动真实多进程 `torch.distributed`（规避 Jupyter `mp.spawn` 序列化冲突），全测四大原语',
            '基于 Hockney $\\alpha$-$\\beta$ 模型定量解释为何多卡 PCIe 工作站宜用 FSDP/PP/EP 而不宜盲目跨 PCIe 拉大 TP',
          ],
          ablationTip:
            '切换 `#@param COLLECTIVE_OP`（`all_reduce`/`all_to_all`）、`MSG_SIZE_MB`（1 → 256）、`WORLD_SIZE`（2/4/8）与 `MOE_EP_TOKENS_K`，直观看见小包延迟受限区与 MoE AllToAll 带宽瓶颈。',
          hardwareNote:
            '为何为 RTX PRO 6000 / 多卡专属：Colab 单卡无法触发真实 GPU-to-GPU NCCL NVLink/PCIe P2P 链路；在多卡服务器请使用 `torchrun --nproc_per_node=2 labs/03_distributed/lab3_3_nccl_collectives_gpu.py --backend nccl --sizes-mb 4 64 256` 压满实机链路。',
        },
      ],
      quiz: [
        {
          question:
            '在 8 卡节点上运行 1 GB 张量的 Ring AllReduce，测得单次耗时 $t = 5\\text{ ms}$（算法带宽 `algbw` $= 200\\text{ GB/s}$）。该次测试对应的标准总线带宽 `busbw` 是多少？',
          options: [
            '$175\\text{ GB/s}$',
            '$200\\text{ GB/s}$',
            '$350\\text{ GB/s}$',
            '$1600\\text{ GB/s}$',
          ],
          answerIndex: 2,
          explanation:
            '代入公式 $\\text{busbw} = \\text{algbw} \\times \\frac{2(N-1)}{N} = 200 \\times \\frac{2 \\times 7}{8} = 200 \\times 1.75 = 350\\text{ GB/s}$。因为每张卡在 ReduceScatter 和 AllGather 两阶段合计发出 $1.75\\text{ GB}$，物理链路实际承载了 $350\\text{ GB/s}$ 的单向流量。',
        },
        {
          question:
            '当通信组规模 $N$ 扩大到上百张卡且单次同步消息较小时，为什么 NCCL 会优先采用 Tree 算法而不是 Ring 算法执行 AllReduce？',
          options: [
            '因为 Tree 算法不需要任何网络连接',
            '因为 Ring 算法的同步跳数按 $2(N-1)$ 线性增长，小消息时延迟完全被数百跳往返主导；而 Tree 算法将延迟跳数压缩到 $O(\\log N)$',
            '因为 Ring 算法无法支持 FP16 数据类型',
            '因为 Tree 算法传输的总字节数比 Ring 算法少 10 倍',
          ],
          answerIndex: 1,
          explanation:
            '小消息处于 Latency-Bound（延迟受限）区，此时决定耗时的是步数 $\\times$ 单跳延迟而非带宽。Tree 的对数跳数优势在小消息和大节点数下极其显著；大消息进入 Bandwidth-Bound 区后 Ring 或 NVLS 重占上风。',
        },
        {
          question:
            '在 MoE 模型大规模 Expert Parallelism（EP）中，为什么核心通信原语是 `AllToAll` 而不是 `AllReduce`？',
          options: [
            '因为 `AllReduce` 不能跨机器运行',
            '因为每个 Token 被路由器动态派发给不同的远端专家 GPU，每张卡需要向其余各卡发送**互不相同**的 Token 子集并在计算完成后按原路径回收，这正是 `AllToAll` 的语义',
            '因为 `AllToAll` 的硬件带宽比 `AllReduce` 大 10 倍',
            '因为 MoE 模型没有梯度同步',
          ],
          answerIndex: 1,
          explanation:
            'AllReduce 是对所有卡的同维张量做规约求和；而 MoE EP 是典型的稀疏数据重排（Scatter-Gather 路由分发与回收），必须依赖 AllToAll（如 DeepSeek 开源的 `DeepEP` 低延迟核）。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 6–7 章 · 超节点 NVLink/UB 与 RDMA/RoCE 数据中心网络',
          note: '系统拆解超节点物理拓扑、集合通信原语字节模型与大规模集群网络拥塞控制。',
        },
        {
          sourceId: 'hf-ultrascale-playbook',
          sourceTitle: 'The Ultra-Scale Playbook (Hugging Face)',
          location: 'Collectives & NCCL Cost Modeling',
          note: '清晰图解 AllReduce / AllGather / ReduceScatter / AllToAll 的数据流与带宽公式。',
          url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering (Chris Fregly)',
          location: 'Ch 2 & Ch 4 · Grace Blackwell NVLink / NVSwitch & Distributed Networking',
          note: '涵盖 NVSwitch/NVLS、GPUDirect RDMA 与真实 NCCL 调优参数清单。',
          url: 'https://aispe.notlate.cn/',
        },
        {
          sourceId: 'deepseek-open-infra',
          sourceTitle: 'DeepSeek Open-Infra: DeepEP',
          location: '`deepseek-ai/DeepEP` · NVLink + RDMA Native FP8 All-to-All Library',
          note: '工业界针对 MoE EP 打造的超低延迟/高吞吐双模式 All-to-All 通信库标杆。',
          url: 'https://github.com/deepseek-ai/open-infra-index',
        },
      ],
    },

    // =========================================================================
    // Lesson 3.2: Intra-Model Sharding (TP, SP & CP RingAttention)
    // =========================================================================
    {
      id: 'mod3-tp-sp-cp',
      moduleId: 'mod3',
      number: '3.2',
      title: '模型内切分：张量并行 TP、序列并行 SP 与上下文并行 RingAttention',
      subtitle: '推导 Megatron 2-AllReduce 代数、SP 零额外通信省 $TP\\times$ 激活，以及百万上下文环状注意力',
      readingMinutes: 17,
      difficulty: '硬核',
      tags: ['Megatron TP', 'Column/RowParallel', 'Sequence Parallelism', 'RingAttention', 'Zig-Zag Causal'],
      summary:
        '当单层权重或超长序列激活已经超出单卡承受能力，或者需要极致压低推理延迟时，必须深入每一层 Transformer 内部实施矩阵与序列级切分。本课严格推导 Megatron TP、SP「免费午餐」与 CP RingAttention 的数学等价性与通信/显存收益账本。',
      oldVsNew: {
        oldTitle: '朴素切分直觉：把每个线性层输出都 AllGather 汇总，以为每层并行都会带来海量通信',
        oldDesc:
          '只做经典 TP 时，RMSNorm / Dropout / Residual 仍被迫在每张卡上完整保存重复的序列激活，且难以支撑 128K–1M 超长序列注意力。',
        newTitle: '2025–2026 模型内协同切分：Megatron TP + SP 零开销融合 + CP (RingAttention Zig-Zag)',
        newDesc:
          '通过 ColumnParallel + RowParallel 把每层通信锁死为 2 次同步；SP 将 AllReduce 拆为 RS+AG 实现零额外字节通信却将非 TP 激活显存缩小 $TP$ 倍；CP 将百万级序列沿环异步重叠。',
        whyChanged:
          '在现代 70B+ 与 128K+ 长上下文训练中，激活显存随序列长度剧烈膨胀，单一 TP 既装不下超长序列又无法跨机扩展，必须组合 SP 与 CP 协同消解激活墙。',
      },
      sections: [
        {
          id: 'megatron-tp-math',
          heading: 'Megatron 张量并行（TP）：ColumnParallel + RowParallel 精妙配对',
          paragraphs: [
            '对任意两层相邻的线性投影（典型如 SwiGLU FFN 的 $W_{\\text{gate}}/W_{\\text{up}} \\to \\text{SiLU} \\to W_{\\text{down}}$，以及 Attention 的 $W_Q/W_K/W_V \\to \\text{Attn} \\to W_O$），如果两层都按相同方向切分，中间就必须插一次全局通信汇总。**Megatron-LM** 利用分块矩阵乘法代数，将前一层按**列切分（ColumnParallel）**、后一层按**行切分（RowParallel）**：',
            '1) **ColumnParallel**：将 $W_1$ 沿输出维度切成 $TP$ 份 $[W_1^{(0)} \\mid \\dots \\mid W_1^{(TP-1)}]$。各卡输入完整 $X$，并行算出局部输出列块 $Y^{(i)} = X W_1^{(i)}$。由于接下来的 **SiLU 门控逐元素乘**（或 Attention 各头独立计算！）在列维度上完全解耦，**中间不需要任何通信！**',
            '2) **RowParallel**：将 $W_2$ 沿输入维度切成对应的 $TP$ 个行块，各卡执行局部乘积 $Z^{(i)} = \\sigma(Y^{(i)}) W_2^{(i)}$，最终仅在出口处执行 **1 次 `AllReduce(SUM)`** 即可精确还原完整输出 $Z = \\sum_i Z^{(i)}$！',
            '因此，一整层标准 Transformer Block（Attention + FFN）前向严格只需 **2 次 AllReduce**（反向同样只需 2 次 AllReduce），单卡总通信量（BF16）为 $2 \\times 2 \\frac{TP-1}{TP} (B \\cdot S \\cdot d \\cdot 2\\text{B})$。需特别注意 GQA 细节：Attention 沿头数维度切分，若 $n_{kv} = 8$ 而 $TP = 8$ 则每卡刚好 1 个 KV 头；一旦 $TP > n_{kv}$ 就必须冗余复制 KV 头！',
          ],
          formula: {
            latex: 'X \\begin{bmatrix} W_1^{(0)} & W_1^{(1)} \\end{bmatrix} \\xrightarrow{\\text{逐元素 }\\sigma\\text{（零通信）}} \\begin{bmatrix} H^{(0)} & H^{(1)} \\end{bmatrix} \\begin{bmatrix} W_2^{(0)} \\\\ W_2^{(1)} \\end{bmatrix} = \\underbrace{H^{(0)} W_2^{(0)} + H^{(1)} W_2^{(1)}}_{\\text{仅需 1 次 AllReduce(SUM)}}',
            caption: 'Megatron-LM ColumnParallel → 非线性/多头注意力 → RowParallel 零中间通信分块恒等式。',
          },
        },
        {
          id: 'sequence-parallelism-magic',
          heading: '序列并行（SP）：零额外通信字节的「免费午餐」',
          paragraphs: [
            '在纯 TP 方案中，RMSNorm、Residual Add 和 Dropout 等非矩阵乘算子无法沿隐藏维 $d$ 切分，只能在所有 $TP$ 张卡上**完全重复计算并重复存储**整份形状为 $[B, S, d]$ 的激活张量——这部分看似不起眼的激活在长序列下竟然占据总激活显存的近一半！',
            '**Sequence Parallelism（SP）** 观察到一个惊人的代数事实：**前面推导过，一次 `AllReduce` 底层本来就是 `ReduceScatter + AllGather`！** 既然如此，为什么不在离开 RowParallel 时只做 **`ReduceScatter`**（把求和结果顺手沿序列维 $S$ 切成 $S/TP$ 份分给各卡），让 RMSNorm 与 Residual Add 在每卡仅 $1/TP$ 长度的序列切片上本地计算，等到进入下一段 ColumnParallel 之前再做 **`AllGather`** 恢复完整序列？',
            '核对字节账本，奇迹发生了：原本每块 1 次 AllReduce（发送 $2\\frac{TP-1}{TP}M$），现在变成 1 次 ReduceScatter（$\\frac{TP-1}{TP}M$）加 1 次 AllGather（$\\frac{TP-1}{TP}M$），**单卡总通信字节数严格分毫不差（0 字节额外开销！）**，却白白把非 TP 区域的激活显存与计算量同步削减了 **$TP$ 倍**！在 `lab3_1_tensor_sequence_parallel_sim.py`（TP=4）实测中：标准 TP 每卡通信 **384.00 KB**、Norm/Res 激活 **512.00 KB**；开启 TP+SP 后，通信量变成 192 KB AG + 192 KB RS = **384.00 KB（严格相等）**，而 Norm/Res 激活直接降至 **128.00 KB（精确 4× 节省）**，且前向与单卡最大误差仅 $7.15 \\times 10^{-7}$！',
          ],
          callout: {
            type: 'quant',
            title: '工程师黄金法则：只要开启了 TP，就应该默认同时开启 SP！',
            body: '由于 TP+SP 与纯 TP 具有**完全相同的通信总量**，且将 AllReduce 拆分后反而更利于把 AllGather/ReduceScatter 与相邻 GEMM 做异步通信重叠（如 Async TP / Userbuffer Overlap），2025–2026 的 Megatron-Core 与 TorchTitan 训练配方均默认将 TP 与 SP 绑定使用。',
          },
          table: {
            headers: ['模型内切分模式（`lab3_1` TP=4 实测）', 'AllReduce / 卡', 'AllGather / 卡', 'ReduceScatter / 卡', '单卡总通信量', 'Norm/Res 激活显存 / 卡'],
            rows: [
              ['Standard TP (TP=4)', '384.00 KB', '0 B', '0 B', '**384.00 KB**', '512.00 KB'],
              ['**TP + SP (TP=4)**', '**0 B**', '**192.00 KB**', '**192.00 KB**', '**384.00 KB (零增加!)**', '**128.00 KB (精确 4× 削减!)**'],
            ],
          },
        },
        {
          id: 'context-parallelism-ring',
          heading: '上下文并行（CP）与 RingAttention：突破百万级长文本显存墙',
          paragraphs: [
            'SP 虽然切分了 Norm 和 Residual，但进入 Attention 计算时依然把全长序列 AllGather 回了单卡，因此一旦序列长度飙升至 **128K–1M**，单卡仍然装不下全长 $Q, K, V$ 与激活。这时就需要第四维切分——**Context Parallelism（CP，典型算法为 RingAttention）**。',
            'RingAttention 把长序列沿时间步均匀切分给 $CP$ 张卡：每张卡只永远持有本地对应的 $Q_i$ 块，而将本地的 $(K_i, V_i)$ 块沿逻辑环异步发给下一张卡、同时接收上一张卡发来的 $(K_j, V_j)$ 块，每收到一块就借助 **FlashAttention 的 Online Softmax 增量归约**更新本地输出 $O_i$！共经 $CP - 1$ 轮接力后，每张卡都看遍了全序列 KV 却从不在单卡集齐完整 KV。',
            '核心优化点在于 **计算与 P2P 通信完全重叠**：只要单块 FlashAttention 计算耗时 $T_{\\text{attn}} \\propto (S/CP)^2 d_h$ 覆盖一跳 KV 传输时间 $T_{\\text{comm}} \\propto (S/CP) \\cdot n_{kv} d_h$（在 GQA/MLA 压缩 KV 后极易满足！），RingAttention 的扩展几乎零开销！此外，由于 **Causal Mask** 是下三角矩阵，若按顺序直接切分 `[0..3]`，0 号卡只需算 1/8 三角区域而 3 号卡要算全量区域导致严重负载失衡——现代系统采用 **Zig-Zag 负载均衡切分**（每张卡拿「头尾对称」两小段，如 0 号卡拿第 0 段与第 7 段，1 号卡拿第 1 段与第 6 段），完美拉平每张卡的有效三角计算量！',
          ],
          callout: {
            type: 'warning',
            title: '为什么 Zig-Zag 切分在 RingAttention 中不可或缺？',
            body: '在 $CP=4$ 顺序切分下，最慢卡（Rank 3）的有效注意力计算量是平均值的 **1.75 倍**，其余 3 张卡大量空等；改为对称 Zig-Zag 切分后，每张卡的三角块面积严格相等，负载均衡度直接拉满至 **100%**！',
          },
        },
        {
          id: 'tp-sp-code',
          heading: 'Megatron TP 与 SP 关键切分逻辑实现',
          paragraphs: [
            '以下精炼代码演示了 ColumnParallel + RowParallel 如何精确等价于单卡 SwiGLU FFN，以及 SP 如何用 `ReduceScatter` 接管输出并缩减下游 Norm 激活（完整含 GQA 与反向梯度验证见 `lab3_1_tensor_sequence_parallel_sim.py`）：',
          ],
          code: {
            lang: 'python',
            filename: 'megatron_tp_sp_core.py',
            caption: 'Megatron ColumnParallel / RowParallel 与 Sequence Parallelism 核心等价演示',
            content: `import torch
import torch.nn.functional as F

def tp_sp_swiglu_block(
    x_seq_shards: list[torch.Tensor],   # SP 状态: 每卡仅持有 [B, S/TP, d]
    w_gate_cols: list[torch.Tensor],    # ColumnParallel: [d_ff/TP, d]
    w_up_cols: list[torch.Tensor],      # ColumnParallel: [d_ff/TP, d]
    w_down_rows: list[torch.Tensor],    # RowParallel:    [d, d_ff/TP]
) -> list[torch.Tensor]:
    tp = len(x_seq_shards)
    # 1. SP -> TP 入口: AllGather 沿序列维拼接成完整 [B, S, d]
    x_full = torch.cat(x_seq_shards, dim=1)

    # 2. 各卡独立执行 ColumnParallel -> SwiGLU -> RowParallel (零中间通信!)
    partials = []
    for rank in range(tp):
        gate = F.linear(x_full, w_gate_cols[rank])
        up = F.linear(x_full, w_up_cols[rank])
        local_out = F.linear(F.silu(gate) * up, w_down_rows[rank])  # [B, S, d]
        partials.append(local_out)

    # 3. TP -> SP 出口: ReduceScatter = 求和后再沿序列维切分给各卡!
    reduced_full = sum(partials)
    return list(torch.chunk(reduced_full, tp, dim=1))   # 每卡重回 [B, S/TP, d]!`,
          },
        },
      ],
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 3.1: Megatron 张量并行 TP、序列并行 SP 与 RingAttention 上下文并行',
          notebookPath: 'labs/notebooks/03_1_tensor_sequence_and_ring_parallel.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_1_tensor_sequence_and_ring_parallel.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_1_tensor_sequence_and_ring_parallel.ipynb',
          filePath: 'labs/03_distributed/lab3_1_tensor_sequence_parallel_sim.py',
          command: 'labs/.venv/bin/python labs/03_distributed/lab3_1_tensor_sequence_parallel_sim.py',
          goal: '从零验证 Megatron TP=4 前向与反向梯度（$dX, dW$）精确等价、SP 零额外通信字节换 **4.0×** Norm/Residual 激活削减，以及 RingAttention CP=4 分块 Online Softmax 等价与计算-通信重叠拐点。',
          expectedSignal:
            'Megatron TP=4 前向/`dX`/`dW` 误差分别为 `2.98e-07` / `3.28e-07` / `0.00e+00`；SP 通信增量严格 `0.0 B` 且激活降 **4.0×**；RingAttention CP=4 因果误差仅 `3.58e-07`，9 项 `assert` 全绿！',
          keyHighlights: [
            'Megatron TP=4 前反向全链条等价验证：输出 `2.98e-07`、输入梯度 `3.28e-07`、权重梯度 **`0.00e+00`**',
            'Sequence Parallelism 精确零额外通信字节（AllReduce → RS+AG）换取 **4.0×** Norm/Residual 激活节省',
            '手写 RingAttention CP=4 分块 Online Softmax（误差 `3.58e-07`）并绘制计算/P2P 通信重叠临界曲线',
          ],
          ablationTip:
            '在 `#@param` 中切换 `INTERCONNECT`（`NVLink_900GBs` / `PCIe5_128GBs` / `IB_RDMA_50GBs`）并调节 `TP_SIZE`、`CP_SIZE` 与 `SEQ_LEN_K`（8 → 128），直观观测跨节点拉大 TP 的通信崩塌与长上下文下 RingAttention 重叠收益！',
        },
        {
          tier: 'mac',
          title: 'Mod 3 自动化单元测试套件（8 项分布式数值与调度断言）',
          filePath: 'labs/03_distributed/test_mod3.py',
          command: 'labs/.venv/bin/pytest labs/03_distributed/test_mod3.py -v',
          goal: '自动断言 TP 前反向梯度等价、SP 字节守恒、1F1B 气泡公式与 ZeRO-1/2/3 多步训练权重零误差。',
          expectedSignal: '`8 passed`，前反向梯度与单卡基线严格对齐。',
        },
      ],
      quiz: [
        {
          question:
            'Megatron-LM 的张量并行（TP）将 FFN 的第一层设为 ColumnParallel、第二层设为 RowParallel，这样设计最直接的收益是什么？',
          options: [
            '可以省略 SwiGLU 的 SiLU 激活函数',
            '第一层按列切分后各卡的输出通道相互独立，中间逐元素非线性激活无需任何通信，直到第二层 RowParallel 出口才需执行 1 次 AllReduce',
            '能够把模型总参数量减少一半',
            '使得 TP 可以零代价跨越低速以太网扩展到 1024 张卡',
          ],
          answerIndex: 1,
          explanation:
            '如果第一层按行切分，必须先做一次 AllReduce 才能把完整值送进非线性函数 $\\sigma(a+b) \\ne \\sigma(a)+\\sigma(b)$；按列切分让非线性计算完全本地化，将整个 FFN 子层的通信压缩到仅出口 1 次同步。',
        },
        {
          question:
            '为什么在 Megatron TP 基础上开启 Sequence Parallelism（SP）被称为「零额外通信的免费午餐」？',
          options: [
            '因为 SP 彻底取消了卡间通信',
            '因为 SP 把原本 1 次 AllReduce（通信量 $2\\frac{TP-1}{TP}M$）等价拆成 1 次 ReduceScatter（$\\frac{TP-1}{TP}M$）+ 1 次 AllGather（$\\frac{TP-1}{TP}M$），通信总字节严格不变，同时把 Norm/Residual/Dropout 激活显存缩小 $TP$ 倍',
            '因为 SP 把激活全部存到了硬盘',
            '因为 SP 只在 Batch=1 推理时生效',
          ],
          answerIndex: 1,
          explanation:
            '基于恒等式 $\\text{AllReduce} \\equiv \\text{ReduceScatter} + \\text{AllGather}$，SP 仅仅把原本合并在一起的两段通信挪到了 Norm/Residual 前后，零额外通信代价即消除非 TP 区域的激活冗余。',
        },
        {
          question:
            '在使用 Context Parallelism（RingAttention）训练 128K 超长因果语言模型时，为什么要采用「Zig-Zag 头尾对称切分」而不是直接顺序切分序列？',
          options: [
            '因为顺序切分会破坏 RoPE 位置编码',
            '因为 Causal Mask 是下三角矩阵，顺序切分导致靠后的 Rank 计算量远大于靠前的 Rank 产生严重长尾空等；Zig-Zag 让每张卡均衡分担头尾两段，使各卡有效计算量完全相等',
            '因为 Zig-Zag 可以把 KV Cache 压缩 10 倍',
            '因为 NCCL 不支持顺序张量传输',
          ],
          answerIndex: 1,
          explanation:
            '下三角矩阵第 $k$ 块的面积正比于 $k$，将第 $k$ 块与倒数第 $k$ 块配对分给同一张卡（$k + (2CP-1-k) = \\text{const}$），即可让所有 GPU 的有效注意力量严格一致。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'hf-ultrascale-playbook',
          sourceTitle: 'The Ultra-Scale Playbook (Hugging Face)',
          location: 'Tensor Parallelism, Sequence Parallelism & Context Parallelism (Ring Attention)',
          note: '配有极佳的 TP/SP/CP 切分动画与 Zig-Zag 因果掩码负载均衡图解。',
          url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 6 章 · 超节点六种并行与通信体积推导',
          note: '对 TP/SP/CP 通信延迟、计算重叠临界长度进行了严谨定量建模。',
        },
        {
          sourceId: 'jax-scaling-book',
          sourceTitle: 'How to Scale Your Model (DeepMind / JAX Scaling Book)',
          location: 'Part 4–5 · Tensor & Sequence Sharding',
          note: '从张量分片代数视角统一解释 Column/RowParallel 与集合通信转换。',
          url: 'https://jax-ml.github.io/scaling-book/',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering',
          location: 'Ch 4 & Ch 15 · Intra-Node TP & Inter-Node Scaling',
          note: '结合真实集群 Profiling 展示 TP 跨出 NVLink 域后的性能断崖。',
          url: 'https://aispe.notlate.cn/',
        },
      ],
    },

    // =========================================================================
    // Lesson 3.3: Pipeline 1F1B/ZeroBubble, ZeRO/FSDP2 & 5D Parallelism
    // =========================================================================
    {
      id: 'mod3-pp-zero-5d',
      moduleId: 'mod3',
      number: '3.3',
      title: '流水线并行 1F1B/ZeroBubble、ZeRO/FSDP2 与 5D 并行规划',
      subtitle: '掌握流水线气泡公式、ZeRO-1/2/3 的 $16\\Psi$ 显存切分，以及大规模集群 5D 拓扑决策树',
      readingMinutes: 18,
      difficulty: '硬核',
      tags: ['Pipeline 1F1B', 'Interleaved / DualPipe', 'ZeRO-1/2/3', 'FSDP2', '5D Parallelism'],
      summary:
        '完成大规模分布式系统的最后两块拼图：跨节点按层切分的**流水线并行（PP：GPipe → 1F1B → Interleaved → Zero-Bubble / DualPipe）**，以及按数据并行域消除冗余的 **ZeRO-1/2/3 & PyTorch FSDP2**，最终融会贯通为面向真实集群的 5D 并行全局规划方法论。',
      oldVsNew: {
        oldTitle: '旧式扩展方案：盲目堆砌朴素 DDP 或早期 GPipe 流水线',
        oldDesc:
          'DDP 每张卡冗余拷贝整份 $16\\Psi$ 静态显存（70B 需 1.02 TB 直接 OOM）；GPipe 必须攒齐全部 $m$ 个微批次前向才开始反向，激活显存随 $m$ 线性爆炸。',
        newTitle: '2025–2026 现代 5D 混合并行：FSDP2 + 1F1B/DualPipe + NVLink TP+SP + CP + MoE EP',
        newDesc:
          '1F1B 将峰值在途激活压至 $p$ 份；Zero-Bubble/DualPipe 拆分 $B/W$ 反向近乎消灭流水气泡；FSDP2/ZeRO-3 把 $16\\Psi$ 均摊至 $N$ 卡并用 Prefetch 隐藏额外通信。',
        whyChanged:
          '万亿级模型与千卡集群中没有任何单一并行维度能独善其身——只有按硬件拓扑分层组合 5D 并行，才能同时满足显存容量、高计算效率（MFU）与低通信占比三大约束。',
      },
      sections: [
        {
          id: 'pipeline-schedules',
          heading: '流水线并行（PP）演进：GPipe → 1F1B → Interleaved → Zero-Bubble / DualPipe',
          paragraphs: [
            '**流水线并行（Pipeline Parallelism, PP）** 把模型的 $L$ 层顺序切分给 $p$ 个流水阶段（Stage）。因为仅在阶段交界处传输一次极小的点对点激活张量（$[B_{\\text{micro}}, S, d]$），通信带宽需求远低于 TP，**天然适合跨越低速跨机 RDMA 网络**！把一个全局 Batch 拆成 $m$ 个微批次（Micro-batches）送入流水线后，不同调度策略在「气泡率（Bubble Fraction）」与「峰值在途激活（Peak In-Flight Activations）」上拉开巨大差距：',
            '- **GPipe**：先跑完所有 $m$ 个微批次前向（$F_0 \\dots F_{m-1}$），再倒序跑全部反向。虽然理论气泡率为 $\\frac{p-1}{m+p-1}$，但 Stage 0 在反向开始前必须同时缓存全部 **$m$ 份**前向激活，增大 $m$ 降气泡就会瞬间撑爆激活显存！',
            '- **1F1B（One Forward One Backward）**：Warmup 阶段仅启动 $p$ 个微批次填满管线，进入稳态后严格交替执行 **1 次前向 + 1 次反向**，及时释放已反传微批次的激活！虽然理论气泡率与 GPipe 同为 $\\frac{p-1}{m+p-1}$（例如 `lab3_2` 中 $p=4, m=8$ 时精确为 **27.3%**），但峰值在途激活从 $m$ 锐减至 **$p$**（8 → 4 减半）！',
            '- **Interleaved 1F1B（虚拟阶段数 $v$）**：每张卡不连续放 $L/p$ 层，而是交错负责 $v$ 个更小的模型块（Virtual Pipeline Stages），将气泡率直接缩小 $v$ 倍至 $\\frac{p-1}{v\\cdot m + p - 1}$（$p=4, m=8, v=2$ 气泡降至 **15.8%**），代价是 P2P 通信次数增至 $v$ 倍。',
            '- **Zero-Bubble & DeepSeek DualPipe**：反向传播天然可拆为两部分——**输入梯度 $B$**（决定上游阶段能否继续反传，位于关键路径）与**权重梯度 $W$**（只更新本层参数，**完全不在关键路径上！**）。Zero-Bubble 将 $W$ 延迟调度去精准填满流水气泡，把气泡率压向近乎 0%；**DeepSeek DualPipe** 更进一步从流水线两端同时双向喂入微批次，让每个阶段的前向/反向计算与跨节点 MoE All-to-All 通信实现 100% 双向重叠（代价是需在两端存储两份模型权重副本）。',
          ],
          formula: {
            latex: '\\text{Bubble}_{\\text{GPipe / 1F1B}} = \\frac{p - 1}{m + p - 1}, \\qquad \\text{Bubble}_{\\text{Interleaved}(v)} = \\frac{p - 1}{v \\cdot m + p - 1}',
            caption: '流水线气泡占比解析式：增大微批次 $m$ 或虚拟阶段数 $v$ 可压低气泡，而 1F1B 解耦了 $m$ 与激活显存峰值。',
          },
          table: {
            headers: ['流水线调度策略（$p=4, m=8$）', '理论气泡率', '峰值在途激活', 'P2P 通信次数', '核心系统权衡'],
            rows: [
              ['GPipe', '27.3%', '$m = 8$ 份', '1×', '最简单，但增大 $m$ 必然触发激活显存 OOM'],
              ['**1F1B (Steady-State)**', '**27.3%**', '**$p = 4$ 份**', '**1×**', '工业界基线：气泡不变，激活显存独立于 $m$'],
              ['Interleaved 1F1B ($v=2$)', '15.8%', '$\\approx p$ 份（略增）', '$v = 2\\times$', '气泡减半，但小微批次下 P2P 延迟变敏感'],
              ['Zero-Bubble (ZB-H2)', '$\\approx 0\\%$', '$\\approx p$ 份', '1×', '拆分反向为 $B$ 和 $W$，用 $W$ 填满气泡'],
              ['**DeepSeek DualPipe**', '**极低（双端重叠）**', '**双端较高**', '**与 A2A 完全重叠**', '专为超大规模 MoE 隐藏跨机 All-to-All 设计，需双份参数显存'],
            ],
          },
        },
        {
          id: 'zero-fsdp2-sharding',
          heading: 'ZeRO-1/2/3 与 PyTorch FSDP2：把 16Ψ 显存冗余切干净',
          paragraphs: [
            '标准 BF16 + FP32 AdamW 混合精度训练中，模型总参数量 $\\Psi$ 对应 **$16\\Psi$ 字节**静态显存：$2\\Psi$（BF16 权重）+ $2\\Psi$（BF16 梯度）+ $12\\Psi$（FP32 Master Weights $4\\Psi$ + AdamW 一/二阶矩 $8\\Psi$）。对于 70B 模型，光静态显存就高达 **1.02 TB**——经典 DDP 让每张卡都完整复制这 1.02 TB，纯属巨大浪费！',
            '**ZeRO（Zero Redundancy Optimizer）** 与 PyTorch 原生 **FSDP / FSDP2** 在数据并行组（$N$ 卡）内逐级消除三份冗余，同时通信量变化极具洞察力（精准对齐 `lab3_2` 70B 跨 8 卡实测）：',
            '- **ZeRO-1（仅切分优化器状态 $12\\Psi$）**：每卡静态显存从 1.02 TB 暴跌至 **358.56 GB**（$4\\Psi + 12\\Psi/N$）。反向后先 ReduceScatter 梯度让每卡更新自己的 $1/N$ 优化器状态，再 AllGather 更新后的参数——**总通信量仍为 $2\\Psi$，与 DDP 严格相同（零额外通信）！**',
            '- **ZeRO-2（切分优化器 + 梯度 $14\\Psi$）**：每卡进一步降至 **244.47 GB**（$2\\Psi + 14\\Psi/N$），总通信量**依然保持 $2\\Psi$**！',
            '- **ZeRO-3 / FSDP2（全量切分参数 + 梯度 + 优化器 $16\\Psi$）**：每卡静态显存直降至 **130.39 GB**（严格 $16\\Psi/N$，较 DDP 暴降 8×！）。由于每张卡平时只存 $1/N$ 权重，前向算到第 $l$ 层前需 `AllGather` 收集该层完整权重、算完即刻释放；反向算到该层时需再 `AllGather` 一次权重并 `ReduceScatter` 梯度——因此总通信量从 $2\\Psi$ 增至 **$3\\Psi$**（增加 50%），但在工程上通过异步 **Prefetch（算第 $l$ 层时提前 AllGather 第 $l+1$ 层）** 可将这多出的 $1\\Psi$ 几乎完全隐藏！',
          ],
          formula: {
            latex: 'M_{\\text{DDP}} = 16\\Psi, \\quad M_{\\text{ZeRO-1}} = 4\\Psi + \\frac{12\\Psi}{N}, \\quad M_{\\text{ZeRO-2}} = 2\\Psi + \\frac{14\\Psi}{N}, \\quad M_{\\text{FSDP2/ZeRO-3}} = \\frac{16\\Psi}{N}',
            caption: 'ZeRO/FSDP 静态显存账本：ZeRO-1/2 通信量仍为 $2\\Psi$，ZeRO-3/FSDP2 通信量增至 $3\\Psi$ 但实现了全静态状态线性切分。',
          },
          table: {
            headers: ['数据并行策略（70B 模型，DP=8 实测）', 'Params / 卡', 'Grads / 卡', 'Opt States / 卡', '单卡静态显存总计', '每步通信量'],
            rows: [
              ['DDP (ZeRO-0)', '130.39 GB', '130.39 GB', '782.31 GB', '1.02 TB', '$2.0\\,\\Psi$'],
              ['ZeRO-1 (OS)', '130.39 GB', '130.39 GB', '97.79 GB', '358.56 GB', '$2.0\\,\\Psi$'],
              ['ZeRO-2 (OS + G)', '130.39 GB', '16.30 GB', '97.79 GB', '244.47 GB', '$2.0\\,\\Psi$'],
              ['**ZeRO-3 / FSDP2 (OS + G + P)**', '**16.30 GB**', '**16.30 GB**', '**97.79 GB**', '**130.39 GB**', '**$3.0\\,\\Psi$ (可 Prefetch 重叠)**'],
            ],
          },
        },
        {
          id: 'five-d-decision-tree',
          heading: '实战决策树：如何为真实集群规划 5D 并行配置？',
          paragraphs: [
            '面对 8 卡单机、64 卡小集群还是 2048 卡超算，按照「**通信频次从高到低匹配物理带宽从快到慢**」的四步法即可做出接近最优的 5D 规划（总卡数 $= DP \\times TP \\times PP \\times CP$，MoE 额外在 DP/TP 内复用或展开 EP 域）：',
            '1) **第一步：优先装下模型与激活（先看单机 Scale-Up 域）**。单机 8 卡 NVLink 节点跑 70B 训练，先上 **FSDP2 (DP=8)** 或 **TP=8 + SP**；记住只要单卡显存装得下且无需压缩延迟，优先增大 **FSDP2 / DP**（通信可高度异步重叠），仅在单层权重/激活爆显存或推理追求极致低延迟时才拉大 **TP**，且 **TP 严格不超过单机 NVLink 卡数（通常 $\\le 8$）**；',
            '2) **第二步：超长上下文触发 CP**。当训练长度突破 32K–128K、即使开启 Activation Checkpointing + TP+SP 仍爆激活显存时，引入 **CP=2/4/8（RingAttention）**；',
            '3) **第三步：跨机扩展引入 PP / FSDP2 混合（HSDP）**。在跨机 RDMA 上，全集群平铺 FSDP2 会使每层权重切片过碎、AllGather 延迟飙升，此时采用 **HSDP（机内 FSDP2 + 机间 DDP）** 或叠加大规模 **PP（1F1B / Interleaved / DualPipe）** 显著削减跨机通信流量；',
            '4) **第四步：MoE 专属维度 EP**。对 DeepSeek-V3 类 256 专家模型，将专家按 **EP** 分布到 NVLink 超节点或高带宽 RDMA 组内，配以 DeepEP 异步重叠与负载均衡器。',
          ],
          code: {
            lang: 'python',
            filename: 'five_d_memory_planner.py',
            caption: '快速校验 5D 并行配置下每卡静态显存与 1F1B 流水气泡的辅助函数',
            content: `def plan_5d_cluster(
    params_b: float, total_gpus: int,
    tp: int, pp: int, cp: int, zero_stage: int, micro_batches: int, v_stages: int = 1
) -> dict:
    assert total_gpus % (tp * pp * cp) == 0, "total_gpus must divide tp * pp * cp"
    dp = total_gpus // (tp * pp * cp)
    psi_gb = params_b * 1e9 / (1024 ** 3)  # 1 Byte per param in GiB
    model_shard = psi_gb / (tp * pp)       # 模型并行已将参数切分 TP*PP 倍

    if zero_stage == 0:
        static_gb = 16.0 * model_shard
    elif zero_stage == 1:
        static_gb = (4.0 + 12.0 / dp) * model_shard
    elif zero_stage == 2:
        static_gb = (2.0 + 14.0 / dp) * model_shard
    else:
        static_gb = (16.0 / dp) * model_shard

    bubble = 0.0 if pp == 1 else (pp - 1) / (v_stages * micro_batches + pp - 1)
    return {"DP": dp, "TP": tp, "PP": pp, "CP": cp,
            "static_vram_gb_per_gpu": round(static_gb, 2),
            "pp_bubble_pct": round(bubble * 100.0, 1)}

# 64 卡集群训练 70B 模型: TP=8 (机内NVLink), PP=2, CP=1 => DP=4 + ZeRO-1
print(plan_5d_cluster(70.55, 64, tp=8, pp=2, cp=1, zero_stage=1, micro_batches=16, v_stages=2))`,
          },
        },
      ],
      simulator: {
        id: 'distributed-parallel-sim',
        title: '多卡 5D 并行拓扑与集合通信模拟器',
        guidePrompt:
          '切换 1F1B / Interleaved / Zero-Bubble 查看 SVG 流水线甘特图与实时气泡率，并在 8/16/64 卡拓扑中点击任意 Rank 检查其持有的权重/梯度/优化器分片以及 NVLink vs RDMA 通信耗时！',
      },
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 3.2: 1F1B / Interleaved / DualPipe 流水线气泡与 ZeRO / FSDP2 显存拆解',
          notebookPath: 'labs/notebooks/03_2_pipeline_1f1b_and_zero_fsdp.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_2_pipeline_1f1b_and_zero_fsdp.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_2_pipeline_1f1b_and_zero_fsdp.ipynb',
          filePath: 'labs/03_distributed/lab3_2_pipeline_1f1b_and_zero_sim.py',
          command: 'labs/.venv/bin/python labs/03_distributed/lab3_2_pipeline_1f1b_and_zero_sim.py',
          goal: '生成 GPipe vs 1F1B 彩色调度甘特图、对比 4 种主流流水线（含 Interleaved 与 DeepSeek DualPipe）空泡率曲线，并运行真实多步 PyTorch ZeRO-1/2/3 分片 AdamW 验证严格零误差等价。',
          expectedSignal:
            '1F1B 彩色甘特图直显气泡 `27.3%` 且峰值在途激活 `8 -> 4` 减半；真实多步 PyTorch ZeRO-1/2/3 相对 DDP 权重误差 **`0.00e+00`**，DP=4 下 ZeRO-3 状态显存精确降至 **`25.0%`**，10 项 `assert` 全绿！',
          keyHighlights: [
            '可视化 GPipe vs 1F1B 彩色调度甘特图（`27.3%` 气泡，PeakAct `8 -> 4`）与 Interleaved/DualPipe 气泡缩放曲线',
            '在纯 PyTorch 中真实切分参数/梯度/优化器分片，多步 AdamW 权重误差严格 **`0.00e+00`**',
            '内置 $16\\Psi$ 混合精度显存拆解与 5D 并行规划器（70B 跨 8 卡从 1.02 TB 压至 130.39 GB）',
          ],
          ablationTip:
            '调节 `#@param PP_STAGES`（2/4/8）、`MICROBATCHES`（4 → 16）、`VIRTUAL_CHUNKS`（1/2/4）与 `DP_SIZE` / `MODEL_PARAMS_B`（7/32/70），实时观测空泡率下降与单卡静态显存切分边界。',
        },
        {
          tier: 'mac',
          title: 'Mod 3 自动化单元测试套件',
          filePath: 'labs/03_distributed/test_mod3.py',
          command: 'labs/.venv/bin/pytest labs/03_distributed/test_mod3.py -v',
          goal: '验证流水线调度周期数、气泡解析式与 ZeRO-1/2/3 显存节省及数值等价断言。',
          expectedSignal: '`8 passed`，所有分布式算法验证全绿。',
        },
      ],
      quiz: [
        {
          question:
            '在 $p=4$ 个流水线阶段、$m=8$ 个微批次的条件下，1F1B 调度相比传统 GPipe 调度最本质的改进是什么？',
          options: [
            '1F1B 把流水线气泡率从 27.3% 直接降到了 0%',
            '二者理论气泡率相同（均为 $\\frac{p-1}{m+p-1}=27.3\\%$），但 1F1B 提前穿插反向传播并释放已完成微批次的激活，使 Stage 0 峰值在途激活从 $m=8$ 份骤降至 $p=4$ 份',
            '1F1B 省去了所有阶段间的 P2P 通信',
            '1F1B 不需要存储任何权重梯度',
          ],
          answerIndex: 1,
          explanation:
            '1F1B 最大的系统价值是把峰值激活显存从 $O(m)$ 解耦为 $O(p)$——这使得我们可以放心拉大微批次数量 $m$ 去把气泡率压低到 5% 以下，而不必担心激活显存爆炸！',
        },
        {
          question:
            '关于 ZeRO-1、ZeRO-2 与 ZeRO-3 (FSDP2) 在数据并行通信量上的对比，以下哪项是正确的？',
          options: [
            'ZeRO-1、ZeRO-2、ZeRO-3 的通信量全部比 DDP 多 3 倍',
            'ZeRO-1 与 ZeRO-2 的每步总通信量均为 $2\\Psi$（与 DDP 严格相同），而 ZeRO-3 / FSDP2 因前反向均需按层 AllGather 权重，通信量增至 $3\\Psi$（增加 50%，可通过 Prefetch 隐藏）',
            'ZeRO-3 的通信量比 DDP 少一半',
            'ZeRO-2 会改变模型最终训练收敛的数学权重结果',
          ],
          answerIndex: 1,
          explanation:
            'ZeRO 家族与 DDP 在数学上完全等价（`lab3_2` 验证多步权重差异为 `0.00e+00`）；ZeRO-1/2 仅把 DDP 的 AllReduce 拆成 ReduceScatter + AllGather 故通信量恒为 $2\\Psi$，而 ZeRO-3 为省去参数副本多付出前向 1 次 AllGather（+$1\\Psi$）。',
        },
        {
          question:
            'Zero-Bubble 与 DeepSeek DualPipe 能够进一步突破经典 1F1B 气泡率下限的核心洞察是什么？',
          options: [
            '跳过了偶数层的反向传播计算',
            '将每层的反向传播拆分为依赖上游的输入梯度 $B$ 与无跨阶段依赖的权重梯度 $W$，把 $W$ 延迟安排去填充原本闲置的流水线气泡（DualPipe 更结合双向微批次重叠通信）',
            '用 CPU 代替 GPU 执行所有前向计算',
            '把微批次数量固定设为 $m=1$',
          ],
          answerIndex: 1,
          explanation:
            '在经典 1F1B 中，$B$ 和 $W$ 捆绑在一起阻塞上游反传；解耦之后，只要算完 $B$ 就能立刻发给上游阶段，把 $W$ 留作弹性「填缝块」，从而在数学完全等价的前提下逼近零气泡。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'hf-ultrascale-playbook',
          sourceTitle: 'The Ultra-Scale Playbook (Hugging Face)',
          location: 'Pipeline Parallelism (1F1B / Interleaved / Zero-Bubble), ZeRO/FSDP & 5D Recipe',
          note: '千卡实战打磨出的 5D 并行配置决策树与真实通信重叠 Profile。',
          url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook',
        },
        {
          sourceId: 'deepseek-open-infra',
          sourceTitle: 'DeepSeek Open-Infra: DualPipe',
          location: '`deepseek-ai/DualPipe` · Bidirectional Pipeline Overlap Algorithm',
          note: '公开了 DeepSeek-V3 训练期实现计算与跨节点 MoE All-to-All 完全重叠的双向流水调度。',
          url: 'https://github.com/deepseek-ai/open-infra-index',
        },
        {
          sourceId: 'verl-and-torchtitan',
          sourceTitle: 'PyTorch TorchTitan (FSDP2 + 4D Parallelism)',
          location: '`pytorch/torchtitan` · FSDP2 + TP + CP + PP Native Composable Parallelism',
          note: '展示 2025–2026 PyTorch 原生 DeviceMesh 组合 4D/5D 并行的生产参考实现。',
          url: 'https://github.com/pytorch/torchtitan',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 10 章 · ZeRO 显存峰值、1F1B/DualPipe 重叠分析',
          note: '结合真实硬件参数量化分析不同并行切分下的 MFU 与显存生命周期峰值。',
        },
      ],
    },
  ],
};

export default MOD3;
