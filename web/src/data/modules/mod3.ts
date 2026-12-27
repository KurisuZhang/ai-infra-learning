import type { ModuleDef } from '../../types/curriculum';

export const MOD3: ModuleDef = {
  id: 'mod3',
  number: '03',
  title: '分布式并行与高速互联网络',
  subtitle: 'NVLink 超节点与 RDMA 集合通信 · TP/SP/CP 模型内切分 · 1F1B/DualPipe 与 ZeRO/FSDP2 5D 规划',
  estimatedHours: 7,
  accent: 'teal',
  description:
    '从机内 NVLink 与跨机 RDMA 的十倍带宽落差出发，推导集合通信 `algbw`/`busbw`、Megatron TP+SP、RingAttention、1F1B/DualPipe 气泡公式与 ZeRO/FSDP2 显存账本，学会给多卡集群做 5D 并行规划。',
  lessons: [
    // =========================================================================
    // Lesson 3.1: NVLink Supernodes, RDMA & Collective Primitives
    // =========================================================================
    {
      id: 'mod3-interconnect-collectives',
      moduleId: 'mod3',
      number: '3.1',
      title: 'NVLink 超节点、RDMA 网络与集合通信原语',
      subtitle: '从芯片内 3350 GB/s 到跨机 50 GB/s：每跨一层物理边界，带宽直接掉一个数量级',
      readingMinutes: 12,
      difficulty: '进阶',
      tags: ['NVLink & NVSwitch', 'InfiniBand / RoCE', 'AllReduce / AllToAll', 'Ring vs Tree', 'algbw vs busbw'],
      summary:
        '在 H100 集群里，单卡 HBM3 带宽 3350 GB/s，机内 NVLink 单向 450 GB/s，跨机 400G IB 单向只剩 50 GB/s。所有分布式并行切分方案，本质上都是在迁就这三层硬件带宽悬崖。本课讲清五大集合通信原语的字节账本、Ring vs Tree 切换时机，以及 `nccl-tests` 中 `algbw` 与 `busbw` 的准确换算。',
      oldVsNew: {
        oldTitle: '旧做法：把多卡集群当成统一平坦总线，不管拓扑直接拉 DDP 或盲目扩 TP',
        oldDesc:
          '忽视机内 NVLink 与跨机以太网/IB 之间 10×–20× 的带宽差距，看 NCCL 测速表也分不清算法带宽和真实链路带宽。',
        newTitle: '现代超节点拓扑观：按互联速率分层匹配通信原语（高频留机内，低频放跨机）',
        newDesc:
          '机内 NVLink 4.0（900 GB/s）或 Blackwell NVL72（单卡 1800 GB/s）承接高频 TP/EP，跨机 GPUDirect RDMA（400–800 Gbps）承接可重叠的 FSDP2/PP/CP。',
        whyChanged:
          '单卡算力冲上数千 TFLOPS 后，一次没藏住的跨机同步就能让上百张 GPU 一起干等，通信布局必须严格贴合芯片物理互联。',
      },
      sections: [
        {
          id: 'interconnect-hierarchy',
          heading: '三层物理互联落差：PCIe、NVLink 超节点与 GPUDirect RDMA',
          paragraphs: [
            '单机工作站无 NVLink 时靠 **PCIe Gen5 x16**（双向 128 GB/s，单向 64 GB/s），跨 CPU 根复合体时还有明显抖动，适合 FSDP2/PP 而不适合盲目开大 TP。数据中心机内靠 **NVLink / NVSwitch**（Scale-Up）：H100 双向 900 GB/s（8 卡全互联），Blackwell NVLink 5.0 推到 1800 GB/s，GB200 NVL72 更是把 72 颗 GPU 连成一个统一高带宽域。',
            '出了机箱就进入跨机 **GPUDirect RDMA**（InfiniBand NDR 400G / XDR 800G 或 RoCEv2），网卡可以绕过主机 CPU 直接读写远端显存，但单卡单向仍只有 50–100 GB/s——比机内 NVLink 慢一个数量级。这就是「TP 死守机内 NVLink，PP/FSDP/CP 放跨机」的硬物理约束。',
          ],
          callout: {
            type: 'quant',
            title: '记住这组量级：HBM → NVLink → RDMA',
            body: '在 H100 节点上，片内 HBM3 带宽 $3350\\text{ GB/s}$ → 机内 NVLink 单向 $450\\text{ GB/s}$（慢 7.4×）→ 跨机 400G IB 单向 $50\\text{ GB/s}$（再慢 9×，比 HBM 慢 **67×**）。每次跨出更外一层互联，通信成本就跳升近一个量级。',
          },
        },
        {
          id: 'collective-primitives',
          heading: '五大集合通信原语在大模型里各自干什么',
          paragraphs: [
            'NCCL 里最常用的就五种原语（设组内 $N$ 张卡，张量总大小 $M$ 字节）：`AllGather (AG)` 让每卡贡献 $M/N$、最后都拿到完整 $M$（FSDP 前反向拼权重、SP 收集序列）；`ReduceScatter (RS)` 让每卡拿完整 $M$ 按位求和并各自只留 $M/N$（FSDP 归约切分梯度、SP 切分输出）；**AllReduce (AR)** 数学上严格等于 **ReduceScatter + AllGather**（DDP 梯度同步、经典 TP 汇总）。',
            '另外两个专门承接不同数据流：**AllToAll (A2A)** 让每卡把本地数据切成 $N$ 份分别发给不同目标卡，是 MoE Expert Parallelism 分发和回收 token 的核心原语（DeepSeek `DeepEP` 专攻它）；点对点 **P2P Send/Recv** 则是流水线并行和 RingAttention 的传输载体。',
          ],
        },
        {
          id: 'ring-vs-tree-busbw',
          heading: 'Ring vs Tree 算法，以及 NCCL algbw 与 busbw 精确推导',
          paragraphs: [
            '**Ring AllReduce** 把 $N$ 张卡连成环、把数据切成 $N$ 份：先跑 $N-1$ 步 Ring ReduceScatter，再跑 $N-1$ 步 Ring AllGather，每张卡总发送量是 $2\\frac{N-1}{N}M$——带宽利用率几乎不随卡数衰减。但它的总跳数是 $2(N-1)$，遇到几百 KB 的小消息和大集群时，几百跳延迟直接拉爆耗时，所以 NCCL 会自动切到 $O(\\log N)$ 跳数的 **Double-Binary Tree** 或硬件交换机归约 NVLS。',
            '看 `nccl-tests` 报表时别直接拿 `algbw = S / t` 去比硬件网卡速率，必须乘上算法流量系数折算成 **总线带宽 `busbw`**——只有 `busbw` 代表每张卡物理链路实际发出的速率，才能直接跟单向物理带宽上限对齐。',
          ],
          formula: {
            latex: '\\text{algbw} = \\frac{S}{t}, \\qquad \\text{busbw}_{\\text{AllReduce}} = \\text{algbw} \\cdot \\frac{2(N-1)}{N}, \\qquad \\text{busbw}_{\\text{AG / RS / A2A}} = \\text{algbw} \\cdot \\frac{N-1}{N}',
            caption: 'NCCL 标准 `algbw` 与 `busbw` 换算公式：AllReduce 底层跑完 RS+AG 两轮环传递，故系数为 $\\frac{2(N-1)}{N}$。',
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
            '下面这段精简测速逻辑来自 `lab3_3_nccl_collectives_gpu.py`：在 Mac 本地用 `--local-mp 2` 就能走 Gloo 验算 `busbw` 系数，上多卡服务器直接 `torchrun` 压测真实 NCCL 链路。',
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
            '在多卡服务器实测真实 NCCL `busbw` 爬坡曲线；本地单卡/Mac 自动运行 2-rank Gloo 通信压测并输出 4 联互联带宽对比图，6 项 `assert` 全绿。',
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
          options: ['$175\\text{ GB/s}$', '$200\\text{ GB/s}$', '$350\\text{ GB/s}$', '$1600\\text{ GB/s}$'],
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
            '小消息处于 Latency-Bound（延迟受限）区，此时决定耗时的是步数 $\\times$ 单跳延迟而非带宽。Tree 的对数跳数优势在小消息和大节点数下非常明显；大消息进入 Bandwidth-Bound 区后 Ring 或 NVLS 重占上风。',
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
            'AllReduce 是对所有卡的同形状张量做规约求和；而 MoE EP 是稀疏数据重排（路由分发与回收），必须依赖 AllToAll（如 DeepSeek 开源的 `DeepEP` 低延迟核）。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 100–102 讲 · 集合通信原语、Ring/Tree AllReduce 与通信代价模型",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/100",
          level: "L1",
          format: "article",
          qualityScore: 4.8,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: "了解多卡间需要交换梯度或激活",
          readGuide: "连看第 100 讲（AllReduce/AllGather/ReduceScatter/AllToAll 图解）与第 101 讲（Ring AllReduce 为什么是 2(N-1)/N 倍带宽而非随卡数线性恶化）。",
          note: "图解清晰，15 分钟彻底区分五大集合通信原语的输入输出张量形状。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 6.4–6.5 & 7.1 节 · 集合通信代价、超节点物理组织与 RDMA 集群（PDF 第 238–276 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=238",
          pdfPage: 238,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 40,
          isUserSource: true,
          prerequisite: "了解五大集合通信原语定义",
          readGuide: "重点读第 6.4 节 Ring/Tree 通信量与步数模型（p.238）、第 6.5 节 NVLink/NVSwitch 与 UB 超节点拓扑（p.245），以及第 7.1–7.2 节跨机 InfiniBand/RoCE 割集带宽瓶颈（p.271）。",
          note: "把通信理论从抽象图论落实到 PCIe Gen5 / NVLink 5 / 400G RDMA 的物理链路速率上。",
        },
        {
          sourceId: "aispe",
          sourceTitle: "AI Systems Performance Engineering（双语站 · 你的原资料）",
          location: "第 4 章 · 分布式网络通信调优（NVLink / GPUDirect RDMA / NCCL）",
          url: "https://aispe.notlate.cn/chapters/ch04/",
          level: "L2",
          format: "article",
          qualityScore: 4.9,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: "了解网络带宽与延迟基本概念",
          readGuide: "重点读 GPUDirect P2P / GPUDirect RDMA 零拷贝通路、NCCL 通道调优与 `nccl-tests` 中 `algbw` 和 `busbw` 换算公式。",
          note: "集群网络调优与排障最实用的工程参考章节。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · 学车辆的算法工程师",
          location: "NCCL 通信原理：Ring/Tree 怎么选、Simple/LL/LL128 协议与 H100 八卡 topo 解读（27 分钟）",
          url: "https://www.bilibili.com/video/BV1UR1JzKExc",
          level: "L3",
          format: "video",
          qualityScore: 4.8,
          estimatedMinutes: 27,
          isUserSource: false,
          prerequisite: "已了解 Ring AllReduce 基本两阶段（ReduceScatter + AllGather）",
          readGuide: "重点看小消息延迟敏感（LL/Tree）vs 大消息带宽敏感（Simple/Ring）的协议切换，以及如何读懂 `nvidia-smi topo -m` 输出矩阵。",
          note: "极少见把 NCCL 协议层与真实 8×H100 物理拓扑讲透的中文单集。",
        },
        {
          sourceId: "hugging-infra",
          sourceTitle: "Hugging-Infra 模型之下（你的原资料）",
          location: "04_CUDA_and_System_Optimization / 14_Ring_AllReduce_Deep_Dive.ipynb",
          url: "https://github.com/datawhalechina/hugging-infra/blob/main/04_CUDA_and_System_Optimization/14_Ring_AllReduce_Deep_Dive.ipynb",
          level: "L3",
          format: "code",
          qualityScore: 4.6,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: "熟悉 PyTorch 张量切分与分布式 rank 概念",
          readGuide: "跟着 Notebook 用纯代码模拟 Ring ReduceScatter 与 AllGather 每一步的 chunk 发送与累加，验证总通信量恰好为 2(N-1)/N · S。",
          note: "配合本站 `lab3_3_nccl_collectives_gpu.py --local-mp 2` 实测 algbw 与 busbw。",
        },
        {
          sourceId: "deepseek-open-infra",
          sourceTitle: "前沿工程仓库 · DeepSeek DeepEP（NVLink + RDMA 通信库）",
          location: "github.com/deepseek-ai/DeepEP · MoE 专家并行高吞吐/低延迟双模式 All-to-All",
          url: "https://github.com/deepseek-ai/DeepEP",
          level: "L4",
          format: "code",
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: "已掌握基础 NCCL 集合通信原语与 MoE All-to-All 概念",
          readGuide: "精读 README 中的 Normal Mode（NVLink→RDMA 转发，训练/Prefill 高吞吐）与 Low-Latency Mode（纯 RDMA IBGDA 钩子，Decode 极低延迟）设计差异与性能表。",
          note: "代表 2025–2026 超越通用 NCCL 的定制化 GPU-NIC 协同通信前沿。",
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
      subtitle: '拆解 Megatron 每层 2 次 AllReduce、SP 零额外通信省 4× 激活与百万上下文环状切分',
      readingMinutes: 13,
      difficulty: '硬核',
      tags: ['Megatron TP', 'Column/RowParallel', 'Sequence Parallelism', 'RingAttention', 'Zig-Zag Causal'],
      summary:
        '单层权重放不下或者推理想压低延迟时，必须进到每一层 Transformer 内部把矩阵和序列切开。如果每个线性层后面都做同步，通信早就把加速比吃光了。本课推导 Megatron Column/RowParallel 配对、SP 把 AllReduce 拆成 RS+AG 省 $TP\\times$ 激活显存，以及 RingAttention 怎样跑通百万上下文。',
      oldVsNew: {
        oldTitle: '朴素切分思路：每算完一个矩阵就汇总输出；或者只开经典 TP 任由 Norm 激活重复存',
        oldDesc:
          '纯 TP 下 RMSNorm / Residual / Dropout 仍要在每张卡上完整保存重复的序列激活，遇到 128K 长文本很快 OOM。',
        newTitle: '现代层内协同切分：Megatron TP + SP 零额外通信绑定 + CP (RingAttention Zig-Zag)',
        newDesc:
          'ColumnParallel 接 RowParallel 把每层锁死在 2 次同步；SP 把 AllReduce 拆成 RS+AG 不多发 1 字节却把非 TP 激活压小 $TP$ 倍；CP 沿环传递 KV 突破单卡长度墙。',
        whyChanged:
          '长上下文和大模型叠加后，激活显存随序列长度暴涨，单靠 TP 既装不下 128K 激活又无法跨机扩展，必须靠 SP 和 CP 配合消解。',
      },
      sections: [
        {
          id: 'megatron-tp-math',
          heading: 'Megatron 张量并行（TP）：ColumnParallel + RowParallel 配对',
          paragraphs: [
            'SwiGLU FFN 和 Attention 都是「两段线性投影夹一个逐元素或按头独立算子」。**Megatron-LM** 把前一层按列切输出通道（ColumnParallel），各卡拿到互不重叠的列块后，直接本地算 SiLU 门控或各注意力头，**中间零通信**。',
            '后一层再按行切输入通道（RowParallel），各卡算出局部求和项，只在出口做 **1 次 AllReduce(SUM)** 还原完整结果。整层 Transformer Block 前向只花 2 次 AllReduce（Attention 和 MLP 各 1 次），反向同样 2 次。注意 GQA 沿头数切分，一旦 $TP > n_{kv}$ 就会被迫在多张卡上复制同一份 KV 头。',
          ],
          formula: {
            latex: 'X \\begin{bmatrix} W_1^{(0)} & W_1^{(1)} \\end{bmatrix} \\xrightarrow{\\text{逐元素 }\\sigma\\text{（零通信）}} \\begin{bmatrix} H^{(0)} & H^{(1)} \\end{bmatrix} \\begin{bmatrix} W_2^{(0)} \\\\ W_2^{(1)} \\end{bmatrix} = \\underbrace{H^{(0)} W_2^{(0)} + H^{(1)} W_2^{(1)}}_{\\text{仅需 1 次 AllReduce(SUM)}}',
            caption: 'Megatron-LM ColumnParallel → 非线性/多头注意力 → RowParallel 零中间通信恒等式。',
          },
        },
        {
          id: 'sequence-parallelism-magic',
          heading: '序列并行（SP）：不多发 1 字节，白省 TP 倍非矩阵激活',
          paragraphs: [
            '纯 TP 里 RMSNorm、Residual Add 和 Dropout 切不了隐藏通道，只能在每张卡上重复存一份完整 $[B, S, d]$ 激活。**Sequence Parallelism（SP）** 借用了 3.1 课那个恒等式：一次 `AllReduce` 底层本来就是 `ReduceScatter + AllGather`。',
            '既然如此，离开 RowParallel 时改做 `ReduceScatter`（归约完顺手沿序列轴切成 $S/TP$ 分给各卡），让 Norm 和 Residual 在 $1/TP$ 长度上本地算完，进下一个 ColumnParallel 前再做 `AllGather` 拼回全长。`lab3_1`（TP=4）实测结果一目了然：单卡总通信量严格保持 **384.00 KB（0 字节增量）**，Norm/Res 激活直接从 512.00 KB 砍到 **128.00 KB（精确 4× 节省）**！',
          ],
          callout: {
            type: 'quant',
            title: '实操原则：开了 TP 就顺手把 SP 打开',
            body: 'TP+SP 与纯 TP 通信总字节完全一样，而且把整块 AllReduce 拆开后更容易与相邻 GEMM 做异步重叠（Async TP）。Megatron-Core 和 TorchTitan 在开启 TP 时都会默认联动 SP。',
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
          heading: '上下文并行（CP）与 RingAttention：把百万长序列送进逻辑环',
          paragraphs: [
            'SP 进 Attention 前还是把全序列 Gather 回了单卡，128K–1M 上下文依然撑爆显存。**RingAttention（CP）** 把序列切到 $CP$ 张卡上：每张卡只守着自己的 $Q_i$，把 $(K, V)$ 块沿逻辑环异步传给下一张卡，每收到一块就用 Online Softmax 增量更新输出 $O_i$。只要单块注意力计算耗时覆盖一跳 KV 传输耗时（在 GQA/MLA 下很容易满足），通信几乎完全被藏掉。',
            '因果语言模型（Causal Mask）有个坑：下三角矩阵越靠后计算量越大，顺序切分 `[0..3]` 会让 0 号卡早早干完干等 3 号卡。现代框架统一采用 **Zig-Zag 对称切分**——每张卡拿头尾对称两段（如 0 号卡拿第 0 段和第 7 段），把各卡的有效三角计算量彻底拉平。',
          ],
          callout: {
            type: 'warning',
            title: '顺序切分为什么会拖慢 RingAttention？',
            body: '在 $CP=4$ 顺序切分下，最慢的 Rank 3 算力负载是平均值的 **1.75 倍**，其余三张卡大段空等；换成对称 Zig-Zag 切分后，每张卡分到的有效面积严格一致，算力利用率瞬间拉满。',
          },
        },
        {
          id: 'tp-sp-code',
          heading: 'Megatron TP 与 SP 关键切分代码',
          paragraphs: [
            '这段 20 行代码把 `AllGather → ColumnParallel → SwiGLU → RowParallel → ReduceScatter` 串在一起（完整含 GQA 与反向梯度验证见 `lab3_1_tensor_sequence_parallel_sim.py`），跑一遍能看到单卡与 4 卡梯度误差小于 $10^{-6}$。',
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
    # 1. SP -> TP 入口: AllGather 沿序列轴拼接成完整 [B, S, d]
    x_full = torch.cat(x_seq_shards, dim=1)

    # 2. 各卡独立执行 ColumnParallel -> SwiGLU -> RowParallel (零中间通信!)
    partials = []
    for rank in range(tp):
        gate = F.linear(x_full, w_gate_cols[rank])
        up = F.linear(x_full, w_up_cols[rank])
        local_out = F.linear(F.silu(gate) * up, w_down_rows[rank])  # [B, S, d]
        partials.append(local_out)

    # 3. TP -> SP 出口: ReduceScatter = 求和后再沿序列轴切分给各卡!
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
            'Megatron TP=4 前向/`dX`/`dW` 误差分别为 `2.98e-07` / `3.28e-07` / `0.00e+00`；SP 通信增量严格 `0.0 B` 且激活降 **4.0×**；RingAttention CP=4 因果误差仅 `3.58e-07`，9 项 `assert` 全绿。',
          keyHighlights: [
            'Megatron TP=4 前反向全套等价验证：输出 `2.98e-07`、输入梯度 `3.28e-07`、权重梯度 **`0.00e+00`**',
            'Sequence Parallelism 精确零额外通信字节（AllReduce → RS+AG）换取 **4.0×** Norm/Residual 激活节省',
            '手写 RingAttention CP=4 分块 Online Softmax（误差 `3.58e-07`）并绘制计算/P2P 通信重叠临界曲线',
          ],
          ablationTip:
            '在 `#@param` 中切换 `INTERCONNECT`（`NVLink_900GBs` / `PCIe5_128GBs` / `IB_RDMA_50GBs`）并调节 `TP_SIZE`、`CP_SIZE` 与 `SEQ_LEN_K`（8 → 128），直观观测跨节点拉大 TP 的通信崩塌与长上下文下 RingAttention 重叠收益。',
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
            '为什么在 Megatron TP 基础上开启 Sequence Parallelism（SP）不需要增加任何额外通信字节？',
          options: [
            '因为 SP 彻底取消了卡间通信',
            '因为 SP 把原本 1 次 AllReduce（通信量 $2\\frac{TP-1}{TP}M$）等价拆成 1 次 ReduceScatter（$\\frac{TP-1}{TP}M$）+ 1 次 AllGather（$\\frac{TP-1}{TP}M$），通信总字节严格不变，同时把 Norm/Residual/Dropout 激活显存缩小 $TP$ 倍',
            '因为 SP 把激活全部存到了硬盘',
            '因为 SP 只在 Batch=1 推理时生效',
          ],
          answerIndex: 1,
          explanation:
            '基于恒等式 $\\text{AllReduce} \\equiv \\text{ReduceScatter} + \\text{AllGather}$，SP 仅仅把原本合并在一起的两段通信挪到了 Norm/Residual 前后，零额外通信代价就消除了非 TP 区域的激活冗余。',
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
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 105 & 107 讲 · 张量并行（TP）与序列/上下文并行（SP/CP）",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/105",
          level: "L1",
          format: "article",
          qualityScore: 4.8,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: "熟悉矩阵分块乘法的按列/按行切分",
          readGuide: "先读第 105 讲 ColumnParallel + RowParallel 为何只需 1 次 AllReduce 就能跑完整个 MLP/Attention 块，再顺读第 107 讲 SP 与 RingAttention。",
          note: "把 Megatron TP 与长上下文 CP 的切分维度和通信量讲得一清二楚。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 6.2 节 · 六种并行方式（TP / SP / CP / EP 统一对比，PDF 第 222–232 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=222",
          pdfPage: 222,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: "了解基础矩阵切分",
          readGuide: "重点看第 6.2 节把并行方式按「输入维切分 vs 归约维切分」统一归纳的表格，理解为什么 TP 必须锁在机内 NVLink 域内。",
          note: "与 Ultra-Scale Playbook 互相印证，提供严谨的通信量与带宽边界核算。",
        },
        {
          sourceId: "hf-ultrascale-playbook",
          sourceTitle: "The Ultra-Scale Playbook（Hugging Face）",
          location: "Tensor Parallelism、Sequence Parallelism & Context Parallelism 专题",
          url: "https://nanotron-ultrascale-playbook.static.hf.space/index.html#tensor-parallelism",
          level: "L2",
          format: "article",
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: "知道 AllReduce = ReduceScatter + AllGather 的等价分解",
          readGuide: "依次精读 `#tensor-parallelism`、`#sequence_parallelism` 和 `#context_parallelism` 三节：看清 SP 如何在零额外通信字节下把 LayerNorm/Dropout 激活再省 TP 倍，以及 RingAttention 的 Zig-Zag Causal 负载均衡。",
          note: "当前公开资料中图解 TP/SP/CP 最权威的一站式参考。",
        },
        {
          sourceId: "jax-scaling-book",
          sourceTitle: "How to Scale Your Model（Google DeepMind Scaling Book）",
          location: "Sharded Matrices and How to Multiply Them（分片矩阵乘法通信通则）",
          url: "https://jax-ml.github.io/scaling-book/sharding/",
          level: "L2",
          format: "article",
          qualityScore: 4.9,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: "了解爱因斯坦求和标记或基本矩阵乘法维度",
          readGuide: "记住核心规律：只要收缩维（Contracting Dimension）被切分，就必然需要一次 AllReduce/ReduceScatter。",
          note: "读懂这一节后，任何新算子的张量并行通信原语都能 10 秒内推出来。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · ZOMI酱",
          location: "Megatron-LM 张量并行的行切分和列切分核心原理（20 分钟 · 配套 TP 代码剖析 BV1cy411Y7B9）",
          url: "https://www.bilibili.com/video/BV1yw4m1S71Y",
          level: "L3",
          format: "video",
          qualityScore: 4.7,
          estimatedMinutes: 20,
          isUserSource: false,
          prerequisite: "了解 MLP 与 Self-Attention 矩阵乘法流程",
          readGuide: "重点看前向 f/g 共轭算子与反向梯度流中 AllReduce 与 Identity 的对偶关系，随后可对照本站 `lab3_1_tensor_sequence_parallel_sim.py` 验证梯度数值等价。",
          note: "经典且清晰的中文 Megatron TP 图解单集。",
        },
        {
          sourceId: "paper-arxiv",
          sourceTitle: "原始论文 · Megatron-LM SP（Korthikanti et al., 2022）& RingAttention（Liu et al., 2023）",
          location: "arXiv:2205.05198（Sequence Parallelism）& arXiv:2310.01889（RingAttention）",
          url: "https://arxiv.org/abs/2205.05198",
          level: "L4",
          format: "paper",
          qualityScore: 4.8,
          estimatedMinutes: 30,
          isUserSource: false,
          prerequisite: "已跑通 lab3_1 的 TP+SP 梯度等价实验",
          readGuide: "精读 arXiv:2205.05198 的 Figure 3–4（SP 如何拆解 AllReduce）与 Section 4.1 激活显存公式（34sbh + 5as^2b）；长上下文 RingAttention 可跳读 arXiv:2310.01889 的 Figure 1 与通信掩盖条件。",
          note: "这两篇论文完整奠定了现代长上下文训练的 SP + CP 激活显存治理框架。",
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
      subtitle: '70B 模型静态状态要 1.02 TB，如何按物理拓扑组合 PP、ZeRO/FSDP2 与 5D 并行？',
      readingMinutes: 13,
      difficulty: '硬核',
      tags: ['Pipeline 1F1B', 'Interleaved / DualPipe', 'ZeRO-1/2/3', 'FSDP2', '5D Parallelism'],
      summary:
        '70B 模型做 BF16+AdamW 训练，光静态参数、梯度和优化器状态就要 1.02 TB，经典 DDP 每张卡全抄一份根本放不下。本课拆解跨机按层切分的流水线并行（GPipe → 1F1B → Interleaved → Zero-Bubble / DualPipe）与按数据并行域消除冗余的 ZeRO-1/2/3 & FSDP2，最后汇总成一份可落地的 5D 并行选型顺序。',
      oldVsNew: {
        oldTitle: '旧做法：每张卡拷全量状态的 DDP，配朴素 GPipe 流水线',
        oldDesc:
          'DDP 存满 $16\\Psi$ 直接撑爆显存；GPipe 等全部 $m$ 个微批次前向跑完才开始反向，激活显存随 $m$ 线性飙升。',
        newTitle: '现代 5D 混合并行：FSDP2 + 1F1B/DualPipe + 机内 TP+SP + CP + MoE EP',
        newDesc:
          '1F1B 把峰值在途激活压到 $p$ 份；Zero-Bubble/DualPipe 拆分 $B$ 和 $W$ 反向填平气泡；FSDP2 把 $16\\Psi$ 均摊给 $N$ 卡并用 Prefetch 藏住额外 AllGather。',
        whyChanged:
          '上百张卡训百亿/万亿模型时，没有任何单一并行能同时过显存、带宽和气泡三道关，必须按物理拓扑速率把五种并行分层搭起来。',
      },
      sections: [
        {
          id: 'pipeline-schedules',
          heading: '流水线并行（PP）：怎么压低气泡又不撑爆激活？',
          paragraphs: [
            '**流水线并行（PP）** 按层把模型切给 $p$ 个阶段，阶段之间只做低频点对点（P2P）激活传输，特别适合跨机 RDMA。把一个大 Batch 切成 $m$ 个微批次后，GPipe 先跑完所有前向再反向，气泡率是 $\\frac{p-1}{m+p-1}$，但 Stage 0 得同时留着全部 $m$ 份激活；**1F1B** 稳态下交替跑 1 次前向 + 1 次反向及时释放激活，气泡率不变（$p=4, m=8$ 均为 27.3%），峰值在途激活直接从 $m$ 降到 $p$（8 → 4 减半）。',
            '想继续压气泡有两条路：**Interleaved 1F1B** 让每卡错开管 $v$ 个虚拟阶段，把气泡再缩 $v$ 倍至 $\\frac{p-1}{vm+p-1}$（$v=2$ 降到 15.8%），代价是 P2P 次数翻倍；**Zero-Bubble / DeepSeek DualPipe** 则把反向拆成阻塞上游的输入梯度 $B$ 和不阻塞上游的权重梯度 $W$，拿 $W$ 去填满原本空转的气泡（DualPipe 再从双端同时喂入，顺手把跨机 MoE All-to-All 完全藏在计算里）。',
          ],
          formula: {
            latex: '\\text{Bubble}_{\\text{GPipe / 1F1B}} = \\frac{p - 1}{m + p - 1}, \\qquad \\text{Bubble}_{\\text{Interleaved}(v)} = \\frac{p - 1}{v \\cdot m + p - 1}',
            caption: '流水线气泡公式：1F1B 让激活峰值与 $m$ 解耦，放心地拉大 $m$ 就能把气泡压到 5% 以下。',
          },
          table: {
            headers: ['流水线调度策略（$p=4, m=8$）', '理论气泡率', '峰值在途激活', 'P2P 通信次数', '核心系统权衡'],
            rows: [
              ['GPipe', '27.3%', '$m = 8$ 份', '1×', '最简单，但增大 $m$ 必然触发激活显存 OOM'],
              ['**1F1B (Steady-State)**', '**27.3%**', '**$p = 4$ 份**', '**1×**', '工业界基线：气泡不变，激活显存独立于 $m$'],
              ['Interleaved 1F1B ($v=2$)', '15.8%', '$\\approx p$ 份（略增）', '$v = 2\\times$', '气泡减半，但小微批次下 P2P 延迟变敏感'],
              ['Zero-Bubble (ZB-H2)', '$\\approx 0\\%$', '$\\approx p$ 份', '1×', '拆分反向为 $B$ 和 $W$，用 $W$ 填满气泡'],
              ['**DeepSeek DualPipe**', '**极低（双端重叠）**', '**双端较高**', '**与 A2A 完全重叠**', '专为大规模 MoE 隐藏跨机 All-to-All 设计，需双份参数显存'],
            ],
          },
        },
        {
          id: 'zero-fsdp2-sharding',
          heading: 'ZeRO-1/2/3 与 PyTorch FSDP2：把 16Ψ 显存冗余切干净',
          paragraphs: [
            'BF16 + FP32 AdamW 训练的静态状态是 $16\\Psi$（$2\\Psi$ 权重 + $2\\Psi$ 梯度 + $12\\Psi$ FP32 主权重与优化器状态），70B 模型高达 1.02 TB。ZeRO-1 切掉优化器状态（8 卡降至 358.56 GB），**ZeRO-2** 再切掉梯度（降至 244.47 GB），最妙的是两者的每步通信量都还是 **$2\\Psi$**，跟 DDP 一模一样（只是把 AllReduce 拆成了 ReduceScatter + AllGather）。',
            '**ZeRO-3 / FSDP2** 连参数本身也按 $N$ 卡切分，每卡静态显存直接压到 $16\\Psi/N$（70B 跨 8 卡仅 130.39 GB，`lab3_2` 实测多步权重误差严格为 `0.00e+00`）。代价是前向每层算之前要临时 AllGather 权重、算完即释，总通信量从 $2\\Psi$ 涨到 **$3\\Psi$**，靠算第 $l$ 层时异步 Prefetch 第 $l+1$ 层就能基本隐藏。',
          ],
          formula: {
            latex: 'M_{\\text{DDP}} = 16\\Psi, \\quad M_{\\text{ZeRO-1}} = 4\\Psi + \\frac{12\\Psi}{N}, \\quad M_{\\text{ZeRO-2}} = 2\\Psi + \\frac{14\\Psi}{N}, \\quad M_{\\text{FSDP2/ZeRO-3}} = \\frac{16\\Psi}{N}',
            caption: 'ZeRO/FSDP 静态显存账本：ZeRO-1/2 通信量不变（$2\\Psi$），ZeRO-3/FSDP2 增至 $3\\Psi$ 但实现全状态线性切分。',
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
          heading: '给真实集群排 5D 并行的四步选型顺序',
          paragraphs: [
            '按「先装得下、再保带宽匹配、最后压气泡」的顺序排布总卡数 $DP \\times TP \\times PP \\times CP$：第一步先在机内 NVLink 域优先开 FSDP2（好重叠），单层权重装不下或推理压延迟才拉 **TP+SP**，且 $TP$ 严格不超过单机 NVLink 卡数（通常 $\\le 8$）；第二步上下文冲上 32K–128K 激活爆掉时再叠 **CP（RingAttention）**。',
            '第三步跨机扩到数十上百张卡时，全集群平铺 FSDP2 会把单层参数切得太碎，改用 **HSDP（机内 FSDP2 + 机间 DDP）** 或叠加跨机 **PP（1F1B / Interleaved / DualPipe）** 降跨机流量；第四步若是 DeepSeek-V3 这类 256 专家 MoE，再把专家按 EP 撒进高速互联组内并配负载均衡。',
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
          '切换 1F1B / Interleaved / Zero-Bubble 查看 SVG 流水线甘特图与实时气泡率，并在 8/16/64 卡拓扑中点击任意 Rank 检查其持有的权重/梯度/优化器分片以及 NVLink vs RDMA 通信耗时。',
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
            '1F1B 彩色甘特图直显气泡 `27.3%` 且峰值在途激活 `8 -> 4` 减半；真实多步 PyTorch ZeRO-1/2/3 相对 DDP 权重误差 **`0.00e+00`**，DP=4 下 ZeRO-3 状态显存精确降至 **`25.0%`**，10 项 `assert` 全绿。',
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
            '1F1B 最大的系统价值是把峰值激活显存从 $O(m)$ 解耦为 $O(p)$——这使得我们可以放心拉大微批次数量 $m$ 去把气泡率压低到 5% 以下，而不必担心激活显存爆炸。',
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
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 103 & 106 & 109 讲 · ZeRO、流水线并行与 5D 拓扑映射",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/106",
          level: "L1",
          format: "article",
          qualityScore: 4.8,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: "了解多卡训练时显存里存着权重、梯度、优化器状态和激活四类张量",
          readGuide: "读第 103 讲 ZeRO-1/2/3 分片对象与第 106 讲 GPipe → 1F1B 气泡与激活峰值缩减，最后看第 109 讲多维并行如何贴合机内/机间网络。",
          note: "零负担先建立流水线气泡与 ZeRO 显存切分画面感。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · RethinkFun",
          location: "动画理解 PyTorch 大模型分布式训练 DP / DDP / DeepSpeed ZeRO（21 分钟 · 6.2 万播放）",
          url: "https://www.bilibili.com/video/BV1mm42137X8",
          level: "L1",
          format: "video",
          qualityScore: 4.8,
          estimatedMinutes: 21,
          isUserSource: false,
          prerequisite: "了解标准反向传播与 Adam 优化器",
          readGuide: "用动画看透 ZeRO-1（切优化器）、ZeRO-2（加切梯度）、ZeRO-3（加切权重按需 AllGather）三阶段在显存与通信量上的精确权衡。",
          note: "极佳的 ZeRO 入门可视化视频，配合本站 DistributedParallelSim 理解事半功倍。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 6.3 & 10.3 节 · 组合并行与流水调度/通信重叠（PDF 第 233 & 425 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=425",
          pdfPage: 425,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: "熟悉 1F1B 时间线图",
          readGuide: "精读第 425 页起的前向/反向/权重梯度事件模型（ZB-H1 / Interleaved 对比）与习题 10-4，对照第 233 页（第 6.3 节）组合并行规模选择。",
          note: "把流水线气泡公式与真实微批耗时精确对上账。",
        },
        {
          sourceId: "hf-ultrascale-playbook",
          sourceTitle: "The Ultra-Scale Playbook（Hugging Face）",
          location: "5D Parallelism in a Nutshell（ZeRO / PP / Zero-Bubble / DualPipe 与选型决策树）",
          url: "https://nanotron-ultrascale-playbook.static.hf.space/index.html#5d_parallelism_in_a_nutshell",
          level: "L2",
          format: "article",
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: "理解 TP/CP 与基础数据并行",
          readGuide: "结合 `#zero-redundancy-optimizer` 与 `#5d_parallelism_in_a_nutshell` 精读：重点看 Interleaved 1F1B、Zero-Bubble（拆分 B 与 W 梯度）和 DualPipe 双向调度，以及按卡数缩放的 5D 组合顺序。",
          note: "千卡级分布式训练规划的黄金决策树。",
        },
        {
          sourceId: "deepseek-open-infra",
          sourceTitle: "开源调度代码 · DeepSeek DualPipe & PyTorch TorchTitan",
          location: "github.com/deepseek-ai/DualPipe（双向流水线与通信计算完全重叠参考实现）",
          url: "https://github.com/deepseek-ai/DualPipe",
          level: "L3",
          format: "code",
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: false,
          prerequisite: "理解 1F1B 与 MoE All-to-All 通信瓶颈",
          readGuide: "看懂 README 的双向调度甘特图（Forward 与 Backward 交错把 All-to-All 隐藏掉）并运行仓库里的调度验证脚本；FSDP2 实战可衔接 `pytorch/torchtitan`。",
          note: "DeepSeek-V3 能在 2048 张 H800 上高效训练 671B MoE 的核心流水线算法源码。",
        },
        {
          sourceId: "paper-arxiv",
          sourceTitle: "原始论文 · ZeRO（Rajbhandari et al., 2019）& Zero Bubble PP（Qi et al., 2024）",
          location: "arXiv:1910.02054（ZeRO）& arXiv:2401.10241（Zero Bubble Pipeline Parallelism）",
          url: "https://arxiv.org/abs/2401.10241",
          level: "L4",
          format: "paper",
          qualityScore: 4.9,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: "已跑通 lab3_2 的 GPipe/1F1B/ZeRO 模拟并理解反向传播分为 dX（B）与 dW（W）",
          readGuide: "精读 arXiv:2401.10241 的 Figure 1–2（为何把 Backward 拆成 B 和 W 就能把气泡填平到近零）与 Table 1 显存对比；ZeRO 原文重点只看 Table 1 的 16Ψ 显存公式。",
          note: "理解现代近零气泡流水线（ZB-H1/ZB-V/DualPipe）的理论基石。",
        },
      ],
    },
  ],
};

export default MOD3;
