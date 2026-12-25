# API 总览

本节是 FluxVLA API 手册的导航中枢，覆盖以下范围：

- 训练接口（`scripts/train.sh` 与训练配置）
- 评估接口（`scripts/eval.sh` 与评估配置）
- 推理接口（真机/仿真部署相关 Runner、Operator、数据处理）
- 配置接口（`model`、`train_dataloader`、`runner`、`inference`、`eval`）

## 我想做什么？

### 我要训练模型

- 先看训练入口与参数：[`train_eval_scripts`](./train_eval_scripts.md)
- 再看快速开始训练页：[`../start/vla.md`](../start/vla.md)
- 如果是私有数据集：[`../tutorials/private_dataset_config.md`](../tutorials/private_dataset_config.md)

### 我要评估模型

- 先看评估入口与参数：[`train_eval_scripts`](./train_eval_scripts.md)
- 再看快速开始评估页：[`../start/vla-eval.md`](../start/vla-eval.md)

### 我要做推理部署

- 先看推理接口总览：[`inference_interfaces`](./inference_interfaces.md)
- 再看平台化部署教程：[`../tutorials/inference/index.rst`](../tutorials/inference/index.rst)

### 我要改配置

- 先看配置字段索引：[`config_schema`](./config_schema.md)
- 再看完整配置教程：[`../tutorials/config.md`](../tutorials/config/index.rst)

## 手册结构

- [通用约定](./common_conventions.md)：参数写法、路径与命名约定、输入输出字段约定
- [训练/评估脚本接口](./train_eval_scripts.md)：命令入口、位置参数、环境变量、常见覆盖方式
- [模型接口](./model_interfaces.md)：模型组件、注册机制、配置对接
- [数据集接口](./dataset_interfaces.md)：数据结构、字段映射、transform 流水线
- [推理接口](./inference_interfaces.md)：Runner/Operator、平台部署入口
- [配置结构](./config_schema.md)：关键顶层配置键与常见字段

## 相关阅读

- 快速开始：[`../start/index.rst`](../start/index.rst)
- 进阶教程目录：[`../tutorials/index.rst`](../tutorials/index.rst)
- 常见问题：[`../faq.md`](../faq.md)
