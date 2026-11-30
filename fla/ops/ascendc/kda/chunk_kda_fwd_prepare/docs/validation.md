# A5 V1→C2 直写 L1 验证记录

基线为 `7d8aba24`。候选仅优化独立 Prepare 的 A5 满块 V1→C2 搬运，使用 CANN 9.1 的
`asc_copy_ub2l1` 跨行收集 BF16 ND 的 32 B 列块并直接写入 L1 NZ。布局重排
合入 MTE3 搬运，无需另开 4 KiB UB 暂存。尾块继续使用 GM 中转。

## 本机验证

- 从候选代码提取直写分支，用宿主 C++ 模拟 MTE3 burst。对比 1,536 份矩阵，覆盖六个操作数、
  四个 head lane、连续复用和 1/16/32/48/63 行尾块旁路。L1 内容与参考逐位一致，ASan 和 UBSan 通过。
- 逐 lane 核对同步。AIV MTE3 发布 V1 ready，AIC MTE2 消费，再通过 `MTE2_MTE1` 进入 C2。
  C7 改为在 MTE1 取完 RHS 后归还 lane。每个使用过的 lane 保留一份首轮信用，每次 C7 归还一份，
  AIV 在 V0 和尾部 drain 消费。配对脚本在基线与候选均报告 12 项索引别名候选，图检查均无新增报告。

## 设备验收

1. 在支持 `asc_copy_ub2l1` 的 CANN 9.1 环境构建 `ascend950` 单算子包，验证加载版本。
2. 先跑 Prepare ATK 精度，重点覆盖两侧 AIV、满块和短尾交替、同核多 chunk 复用以及
   `none/recompute/save` 三种输出模式。对准备阶段公开输出和完整 forward 输出做基线逐位对比。
3. 跑长序列 E（NTD、BF16、T=65536、Hk=Hv=32、K=V=128、chunk_size=64、
   `cu_seqlens=[0,65536]`），确认实际执行 V2 Prepare。每版预热 5 次、采集 10 次。
   比较 Prepare 及整条 forward 的 `op_summary.Task Duration(us)`。用 MTE2/MTE3 时间线观察
   原来的 C2 workspace 搬入消除后，48 次直接 DMA 和推迟归还 lane 的成本。

Ascend 编译、NPU 精度和性能尚待设备验证。
