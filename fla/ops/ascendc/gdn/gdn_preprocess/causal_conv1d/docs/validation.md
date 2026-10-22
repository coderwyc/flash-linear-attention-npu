# CausalConv1d FN 开发期验证与性能追踪

日期：2026-10-22
当前迭代：iter0009 / F2（W=4 partial state 轮换与 MulAddDst，待实现）

## 1. 固定环境与目标

- 910B4 卡 4、arch22、CANN 9.2.0、固定种子 20260817。
- 基线 wheel：`26.9.1+opt.kda.glm53.devef248b7`；基线：`baseline_card4/summary.csv`。
- 目标：causal_conv1d_fn T=1024/4096/16384，init=true/false 两档；W=4 rolling、无 bias、activation=silu。
- 接受标准：FN 全矩阵 geomean ≥2%，无稳定 case 劣化 >1%；任一 case 劣化 >5% 立即回退。

## 2. 卡 4 bound

| case | baseline µs | AIV vec | main GB/s | 结论 |
| --- | ---: | ---: | ---: | --- |
| T1024 init=false | 215.524 | 92.0% | 477 | 明确 Vector 主导，非 HBM |
| T16384 init=false | 3204.464 | 96.7% | 503 | 明确 Vector 主导，非 HBM |

当前 W=4 rolling 每 token 约 10 次高层 Vector 调用；目标通过 partial state 轮换和 MulAddDst 合并降为约 8 次。反汇编 46 条 BAR.V 中无连续重复对，因此不采用 F1 的 barrier 删除。

## 3. F2 唯一变量与数学约束

只修改 `AdvanceFnLocalPartials` 的 W=4 arch22 路径：

```text
new_s0 = old_s1 + x*w2
new_s1 = old_s2 + x*w1
new_s2 = x*w0
```

- 用两次 MulAddDst + 一次 Mul 替代原 3 Mul + 2 Add，再交换三个 tensor 角色。
- 其他 W、activation、bias、输入输出 MTE、tiling、varlen 和公开接口不变。
- 主要风险：MulAddDst 与原 Mul+Add 的舍入可能不同；len 1/2/3、奇偶长度和 varlen 边界必须先过精度。
- 若不能保持 mixed tolerance 或出现稳定性能退化，回退。

## 4. 验证计划

1. 构建明确 iter.9 wheel，核对实际加载版本。
2. GLM 与 ATK causal_conv1d accuracy；补充 FN T4096、len 1/2/3、奇偶 token、多序列 varlen、init 两档。
3. 确定性：相关 FN case 100 轮逐位一致；56 个指纹保持 shape/dtype/布局，记录数值差异。
4. 性能：FN 全矩阵同会话 baseline/candidate 两轮；重点看 T1024/T16384 的 VEC 和 median 是否同步下降。
5. mssanitizer 沿用用户既有豁免，不记通过。
6. 归档 `iterations/iter0009_conv_fn_partial/`：change、build、精度、性能、分析和 verdict；失败也保留。

## 5. 性能追踪表

| 模型 case | 轮次 / 状态 | 触发证据 | 候选与唯一变量 | 精度结果 | 性能前后值 | 瓶颈变化 | 依据或结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FN 全矩阵 | iter0009 / 待实测 | AIV vec 92%–96.7% | W=4 partial 轮换 + MulAddDst 合并 | 待测 | 待测 | 待测 | 精度或收益不达标则回退 |
