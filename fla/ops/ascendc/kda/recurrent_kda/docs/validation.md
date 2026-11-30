# A5 RecurrentKda 单趟递推验证

基线为 `kernel_perf_improve` 的 `b024ceae`。本轮只改变 arch35 的 `alignK_ == TWO_V_LENGTH`
递推实现。基线对应的历史 R1 回退记录表明，减少 GM 状态写回的收益在同二进制 A/B 中未复现。
历史 R1 PipeUtilization 的 `aiv_vec_time` 为 22.330 µs（`aiv_time` 的 80.9%），用于选择实验方向。

## 已完成

- `op_kernel/arch35/recurrent_kda.h` 的 `ComputeStateStep128` 合并两趟计算，继续按 V 行、token 原顺序推进。
- 用 CPU 模拟向量原语执行基线和候选的 VF 源码。覆盖 288 组、1080 个 token 步，包括 T=1/2/4/8、
  V 行尾块、三种 beta dtype 对应的 UB 行步长、三种 beta 计算模式。每步 FP32 state 和 attention
  逐位一致，ASan/UBSan 检查通过。

## A5 待验证

在同卡、同 CANN 版本和构建参数下，用 `b024ceae` 和候选分别构建并安装单算子包。优先测已有
MTP case A（BF16 Q/K/V、FP32 state、B=1、T=8、Hk=8、Hv=96、K=V=128），随后按原目标逐项测
case B/C/D，并覆盖 T=1。case C 使用 BF16 state，现有 ATK 性能 JSON 只有 case B 且 executor 固定
为 FP32 state，case C 需要用现有模型测例传入 BF16 state。

两版从同一份初始状态和固定输入开始，对比 attention 和 state 的位模式。精度覆盖 V-first/K-first、
显式 state 槽和未写槽、BF16/FP32 state、beta sigmoid 开关。性能按 A→B→A 采集，每轮预热 5 次、
有效采样 10 次，取 `op_summary` 的 `RecurrentKda` kernel `Task Duration(us)` 均值。对原位更新的
用例，各轮使用相同的状态初始化和调用顺序。单独看 `aiv_vec_time` 定位效果，结合两次基线的波动判断收益。
历史目标的验收线为逐 case 加速比 ≥1.20×。设备编译、ATK 和性能数据待补。
