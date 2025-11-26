# Claude Meta-Learning Operator Selection Framework

## 项目目标 (Project Objectives)

实现一个元学习框架，使小型语言模型能够学习生成Python代码来选择和组合最优的提示词优化策略。该框架基于Prompt-R1代码库，通过GRPO（Group Relative Policy Optimization）训练模型发现哪些操作符策略对不同类型的问题最有效。

### 核心创新 (Core Innovation)

不是直接学习解决问题，而是学习：
1. 分析问题特征
2. 生成Python代码选择合适的操作符
3. 应用选定的操作符（Zero-shot, Few-shot, CoT, ReAct等）格式化提示词
4. 使用优化后的提示词解决问题

这实现了**元级别学习**，模型能够发现可泛化的提示工程策略。

---

## 需求分析 (Requirements Analysis)

### 1. 模型选择 (Model Selection)

#### 策略选择器（小模型 - Actor）
- **选择**: gpt-4o-mini
- **原因**:
  - 轻量级，训练成本低
  - 代码生成能力强
  - 推理速度快
- **作用**: 生成Python代码选择操作符

#### 执行器（大模型 - Environment）
- **选择**: GPT-4o-mini
- **原因**:
  - 成本效益高
  - API调用方便
  - 性能稳定
- **作用**: 执行格式化后的提示词，生成答案

### 2. 操作符实现方式 (Operator Implementation)

**选择**: Python函数

**实现细节**:
- 每个操作符作为独立的类实现
- 继承自`PromptOperator`基类
- 实现`apply(question, context)`方法
- 返回格式化后的提示词字符串

**8种操作符**:
1. **Zero-shot**: 直接回答，无示例
2. **Few-shot**: 使用示例引导推理
3. **Chain-of-Thought (CoT)**: 逐步推理
4. **ReAct**: Thought-Action-Observation循环
5. **Self-Ask**: 分解为子问题
6. **PAL (Program-Aided Language)**: 生成代码解决
7. **Plan-and-Solve**: 先规划后执行
8. **Meta-prompting**: 元认知反思

### 3. 训练数据要求 (Training Data Requirements)

**必需字段**:
```python
{
    "prompt": [{"role": "user", "content": "问题内容"}],
    "extra_info": {
        "index": 0,  # 关键：GRPO分组的UID
        "ground_truth": "正确答案"
    },
    "data_source": "数据集标识",
    "reward_model": {
        "style": "rule",
        "ground_truth": ["答案1", "答案2"]
    }
}
```

**支持的数据格式**:
- GSM8K (数学推理)
- 通用问答
- 代码生成
- 自定义格式

---

## 训练流程 (Training Process)

### GRPO训练循环 (GRPO Training Loop)

```
对每个问题 q：

1. 用当前策略 πθ 采样 K 次 operator/operator组合
   示例：K=4
   - Sample 1: ["chain_of_thought", "program_aided"]
   - Sample 2: ["zero_shot"]
   - Sample 3: ["meta_prompting", "self_ask"]
   - Sample 4: ["react"]

2. 对每个采样的策略执行对应 operator pipeline
   - 执行生成的代码
   - 选择操作符
   - 格式化提示词
   - 获得答案 a_k

3. 用 a_k 和 ground truth 计算 reward
   - 正确答案: reward = 1.0
   - 错误答案: reward = 0.0
   - 无效代码: reward = -0.5
   - 无答案: reward = -0.3
   示例rewards: [1.0, 0.0, 1.0, 0.0]

4. 对同一个问题组内做 GRPO 的 advantage 归一化
   mean = 0.5, std = 0.5
   advantages = [(1.0-0.5)/0.5, (0.0-0.5)/0.5, (1.0-0.5)/0.5, (0.0-0.5)/0.5]
              = [+1.0, -1.0, +1.0, -1.0]

5. 用 PPO-style 的比值 + advantage 更新策略网络参数
   - 增加样本0和2的概率（正优势）
   - 降低样本1和3的概率（负优势）
```

### 关键配置参数 (Key Configuration Parameters)

```yaml
# 数据配置
data:
  use_operator_dataset: True  # 启用操作符数据集模式
  train_batch_size: 256       # 基础批次大小（会被K倍乘）

# Actor-Rollout配置
actor_rollout_ref:
  rollout:
    n: 4                      # K：每个问题采样的操作符组���数
    temperature: 0.7          # 较高温度增加多样性

# 算法配置
algorithm:
  adv_estimator: grpo                # 使用GRPO算法
  norm_adv_by_std_in_grpo: True     # 在组内标准化优势
  use_kl_in_reward: True            # KL散度惩罚

# 工具配置
tool:
  tools: ['select_operators']       # 使用操作符选择器
  env: operator                     # 使用操作符环境
  max_turns: 3                      # 最大轮次

# 奖励函数配置
custom_reward_function:
  path: promptr1_agent/src/reward_score/operator_reward.py
  name: compute_operator_reward
```

---

## 架构设计 (Architecture Design)

### 数据流 (Data Flow)

```
问题 (Question)
    ↓
小模型策略 πθ (Small Model Policy)
    ↓
生成代码 (Generated Code)
    ↓
操作符选择 (Operator Selection)
    ↓
格式化提示词 (Formatted Prompt)
    ↓
大模型执行 (Large Model Execution)
    ↓
答案 (Answer)
    ↓
奖励计算 (Reward Computation)
    ↓
 GRPO优势估计 (GRPO Advantage Estimation)
    ↓
策略更新 (Policy Update)
```

### 核心组件 (Core Components)

#### 1. 操作符系统 (`operators.py`)
- 8个操作符类
- 统一的`apply()`接口
- 操作符注册表

#### 2. 操作符选择器工具 (`operator_selector.py`)
- GPT-4o-mini生成代码
- 安全的代码执行环境
- 降级策略（启发式选择）
- 异步批处理

#### 3. 操作符选择环境 (`operator_env.py`)
- 管理交互流程
- 解析工具调用
- 格式化响应
- 批处理优化

#### 4. RL数据集 (`OperatorRLDataset`)
- 元学习指令格式化
- UID管理（GRPO分组）
- 问题提取

#### 5. 奖励函数 (`operator_reward.py`)
- 答案正确性检查
- 精确匹配 (EM)
- F1分数（部分正确）
- 子串匹配
- 代码有效性追踪

---

## 预期学习结果 (Expected Learning Outcomes)

### 训练后模型行为示例

```python
def select_operators(question: str) -> List[str]:
    q_lower = question.lower()

    # 数学问题 → CoT + PAL
    if any(word in q_lower for word in ['calculate', 'compute', 'sum']):
        return ["chain_of_thought", "program_aided"]

    # 复杂推理 → Meta + Self-Ask + CoT
    elif len(question.split()) > 50:
        return ["meta_prompting", "self_ask", "chain_of_thought"]

    # 代码问题 → PAL
    elif 'function' in q_lower or 'code' in q_lower:
        return ["program_aided"]

    # 简单事实 → Zero-shot
    else:
        return ["zero_shot"]
```

### 性能指标 (Performance Metrics)

**训练目标**:
- 代码有效率 > 90%
- 答案准确率提升 > 20%（相比基线）
- 操作符多样性（熵 > 1.5）
- F1分数 > 0.75

**监控指标**:
- 奖励统计（均值、标准差）
- 操作符选择频率
- 代码执行成功率
- 训练损失和KL散度

---

## 实现清单 (Implementation Checklist)

### ✅ 已完成 (Completed)

1. **操作符系统**
   - [x] 8个操作符类实现
   - [x] 操作符注册表
   - [x] 工厂函数

2. **工具和环境**
   - [x] OperatorSelectorTool（代码生成+执行）
   - [x] OperatorSelectionEnv（交互管理）
   - [x] 工具/环境工厂注册

3. **数据和训练**
   - [x] OperatorRLDataset
   - [x] operator_reward.py（奖励函数）
   - [x] main_agent.py修改（支持操作符模式）

4. **配置和脚本**
   - [x] operator_trainer.yaml（训练配置）
   - [x] process_operator_data.py（数据预处理）
   - [x] run_operator_training.sh（启动脚本）

5. **文档**
   - [x] OPERATOR_README.md（完整文档）
   - [x] IMPLEMENTATION_SUMMARY.md（技术细节）
   - [x] QUICKSTART.md（快速开始）
   - [x] claude.md（本文档）

### 🔄 测试计划 (Testing Plan)

#### 单元测试
- [ ] 测试每个操作符的`apply()`方法
- [ ] 测试OperatorSelectorTool的代码生成
- [ ] 测试OperatorSelectionEnv的交互流程
- [ ] 测试奖励函数的各种答案格式

#### 集成测试
- [ ] 端到端测试（2个问题，n=2）
- [ ] 验证GRPO分组逻辑
- [ ] 检查UID传播
- [ ] 验证奖励计算

#### 系统测试
- [ ] 小数据集完整训练（100样本）
- [ ] 检查点保存/加载
- [ ] 推理测试
- [ ] WandB日志验证

---

## 使用指南 (Usage Guide)

### API代理配置 (Proxy Configuration for Servers without VPN)

如果你的服务器无法直接访问OpenAI API，可以通过以下方式配置代理：

```bash
# 设置API代理（选择一个可用的代理服务）
export OPENAI_BASE_URL="https://api.openai-sb.com/v1"  # 或其他代理服务
export OPENAI_API_KEY="your-proxy-api-key"

# 可选：设置不同的模型
export SELECTOR_MODEL="gpt-4o-mini"   # 用于代码生成的小模型
export EXECUTOR_MODEL="gpt-4o-mini"   # 用于执行提示词的大模型
```

常用代理服务：
- API2D: `https://oa.api2d.net/v1`
- OpenAI-SB: `https://api.openai-sb.com/v1`
- CloseAI: `https://api.closeai-proxy.xyz/v1`

### 快速开始 (Quick Start)

```bash
# 1. 准备数据
python process_operator_data.py \
    --input data/questions.json \
    --output data/train.parquet \
    --format generic

# 2. 启动训练
bash run_operator_training.sh \
    --train-data data/train.parquet \
    --val-data data/val.parquet \
    --n-samples 4 \
    --epochs 20

# 3. 测试推理
python -c "
from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool
import json

tool = OperatorSelectorTool()
result = tool.execute({'question': 'Calculate 15 * 23'})
print(json.loads(result['content'])['selected_operators'])
"
```

### 常见问题 (Troubleshooting)

| 问题 | 解决方案 |
|------|----------|
| 所有样本选择相同操作符 | 增加temperature或entropy_coeff |
| 代码执行失败率高 | 检查降级策略，简化系统提示 |
| 奖励过低 | 验证ground truth格式 |
| GRPO不工作 | 检查UID字段、adv_estimator=grpo、n>1 |
| OOM错误 | 减小batch_size或ppo_max_token_len_per_gpu |

---

## 扩展方向 (Future Directions)

### 短期优化
1. **操作符组合学习**: 学习操作符的动态链式组合
2. **Few-shot示例自动生成**: 为FewShotOperator自动生成相关示例
3. **操作符参数化**: 学习操作符的超参数（如CoT步骤数）

### 长期目标
1. **多任务学习**: 同时在多个数据集上训练
2. **知识蒸馏**: 将学习到的策略蒸馏为简单启发式
3. **元元学习**: 学习如何快速适应新任务类型
4. **人类反馈整合**: 结合RLHF优化操作符选择

---

## 技术规格 (Technical Specifications)

### 资源需求
- **GPU**: 8×A100 (建议) 或 8×V100 (最小)
- **内存**: 每GPU约16GB (小模型)
- **存储**: ~50GB（模型+检查点）
- **训练时间**: ~1小时/epoch（1000问题）

### 性能优化
- **批处理**: 工具调用聚合
- **异步执行**: asyncio并发API调用
- **缓存**: vLLM prefix caching
- **混合精度**: FP16/BF16训练

### 安全考虑
- **代码执行**: 受限builtins，无文件系统访问
- **API密钥**: 环境变量管理
- **输入验证**: JSON schema验证
- **超时保护**: 代码执行超时限制

---

## 参考文献 (References)

### 相关论文
1. **GRPO**: "Group Relative Policy Optimization for RLHF"
2. **Prompt-R1**: 原始Prompt-R1框架论文
3. **Chain-of-Thought**: "Chain-of-Thought Prompting Elicits Reasoning in LLMs"
4. **ReAct**: "ReAct: Synergizing Reasoning and Acting in LLMs"

### 相关工具
- **veRL**: ByteDance RL框架
- **vLLM**: 高效LLM推理引擎
- **Ray**: 分布式计算框架

---

## 联系方式 (Contact)

**项目位置**: `/HSS/zty/ZTY/r2_prompt/Prompt-R1`

**关键文件**:
- 操作符: `promptr1_agent/tool/operators.py`
- 选择器: `promptr1_agent/tool/tools/operator_selector.py`
- 环境: `promptr1_agent/tool/envs/operator_env.py`
- 奖励: `promptr1_agent/src/reward_score/operator_reward.py`
- 配置: `promptr1_agent/src/config/operator_trainer.yaml`

**文档**:
- 使用指南: `OPERATOR_README.md`
- 技术摘要: `IMPLEMENTATION_SUMMARY.md`
- 快速开始: `QUICKSTART.md`

---

*文档创建日期: 2025-11-24*
*最后更新: 2025-11-24*
*版本: 1.0*
