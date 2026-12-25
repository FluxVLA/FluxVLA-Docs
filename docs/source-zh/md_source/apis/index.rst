API 手册
==========

本节为你详细介绍 **FluxVLA** 中最核心的 API 接口，帮助用户深入理解框架的 API 设计和使用方式。
这些 API 是面向用户暴露的关键抽象，用于简化 VLA Model Training、Inference 与 Deployment 中的复杂 Data Flow，让用户只需关注高层接口，而无需关心底层实现细节。

本 API 文档围绕“Training/Evaluation/Inference/Config”四条主线组织，建议先阅读 :doc:`overview`，再按主题进入对应章节。

你可以从以下入口快速定位：

- 通用 Rules 与参数约定：:doc:`common_conventions`
- Training 与 Evaluation Script 参数：:doc:`train_eval_scripts`
- Model Interface 与扩展点：:doc:`model_interfaces`
- Dataset Interface 与 Data Flow：:doc:`dataset_interfaces`
- Inference Deployment Interface：:doc:`inference_interfaces`
- Config 字段总览：:doc:`config_schema`

.. toctree::
   :hidden:
   :maxdepth: 2

   overview
   common_conventions
   train_eval_scripts
   model_interfaces
   dataset_interfaces
   inference_interfaces
   config_schema
