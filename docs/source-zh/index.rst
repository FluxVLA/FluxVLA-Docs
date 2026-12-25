.. FluxVLA documentation master file, created by
   sphinx-quickstart on Thu Dec 11 12:07:00 2025.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

FluxVLA Engine文档
====================

.. image:: _static/svg/fluxvla.png
   :width: 900px
   :align: center
   :class: logo-svg

.. raw:: html

   <h1 class="welcome-below-logo" style="text-align: center;">欢迎来到 <b>FluxVLA</b>！</h1>

**FluxVLA Engine** 是面向具身智能应用的全栈端到端工程平台，依托统一配置、标准化接口、模块解耦与可部署性等设计原则，打通从数据到真机部署的完整工程闭环，为产学研提供标准化底座，显著降低 VLA 研发工程门槛。

.. raw:: html

   <!-- ══ 核心模块 ══ -->
   <div class="core-modules-section">
     <div style="text-align:center;margin-bottom:1.2rem;">
       <span class="demo-section-text">核心模块</span>
     </div>
     <div class="core-modules-cluster">
       <div class="core-modules-subrow">
         <a href="md_source/tutorials/framework.html" class="core-module-card core-module-card--featured">
           <div class="core-module-visual">
             <span class="core-module-label">All-in-One 统一配置</span>
             <span class="core-module-desc">Training、Evaluation 与 Deployment 一键切换，同一套配置管理全流程。</span>
           </div>
         </a>
         <a href="md_source/start/vla.html" class="core-module-card">
           <div class="core-module-visual">
             <span class="core-module-label">Modular Training</span>
             <span class="core-module-desc">模块化搭建 VLA Model，配合 FSDP / DDP Distributed Training，高效扩展至多机多卡</span>
           </div>
         </a>
         <a href="md_source/tutorials/inference/triton_inference.html" class="core-module-card">
           <div class="core-module-visual">
             <span class="core-module-label core-module-label-stacked">
               <span class="core-module-l1">Flash 融合</span>
               <span class="core-module-l2">Operator Kernel</span>
             </span>
             <span class="core-module-desc">融合 GPU Operator 与图友好 Inference 路径，面向机器人基座 Model 的高吞吐、低延迟 Inference</span>
           </div>
         </a>
         <a href="md_source/tutorials/inference/rtc.html" class="core-module-card">
           <div class="core-module-visual">
             <span class="core-module-label">引导式轨迹优化</span>
             <span class="core-module-desc">以 Guided RTC 的 prefix / guidance 等方式引导动作轨迹，提升平滑度与实时控制稳定性</span>
           </div>
         </a>
       </div>
     </div>
   </div>

.. raw:: html

   <div class="demo-carousel" style="width:100%;margin:2rem 0;padding:0;">
     <div style="text-align:center;margin-bottom:1.2rem;">
       <span class="demo-section-text">Demo</span>
     </div>
     <!-- Stage: video + description + arrows -->
     <div class="demo-stage">
       <button onclick="demoNav(-1)" class="demo-arrow demo-arrow-left" aria-label="Previous">
         <svg width="28" height="28" viewBox="0 0 24 24" fill="currentColor"><path d="M15.41 7.41L14 6l-6 6 6 6 1.41-1.41L10.83 12z"/></svg>
       </button>
       <div class="demo-stage-inner">
         <div class="demo-video-area">
          <video id="demo-main-video" poster="../videos/thumbs/demo-20260202_RA-BC_Aiming_15x-words.jpg" muted loop playsinline controls preload="none"></video>
         </div>
         <div class="demo-desc-panel" id="demo-desc">
          <div class="demo-desc-title" id="demo-desc-title">1小时叠毛巾</div>
          <div class="demo-desc-text" id="demo-desc-text">叠毛巾任务展示了找取毛巾、对复杂毛巾进行展平、正确折叠、放置四个阶段，这里是持续一小时无失败的15倍速视频记录。</div>
         </div>
       </div>
       <button onclick="demoNav(1)" class="demo-arrow demo-arrow-right" aria-label="Next">
         <svg width="28" height="28" viewBox="0 0 24 24" fill="currentColor"><path d="M8.59 16.59L10 18l6-6-6-6-1.41 1.41L13.17 12z"/></svg>
       </button>
     </div>
     <!-- Thumbnail strip -->
     <div class="demo-thumb-strip">
      <div class="demo-thumb active" role="button" tabindex="0" title="1小时叠毛巾" onclick="demoSelect(0)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(0);}"><img src="../videos/thumbs/demo-20260202_RA-BC_Aiming_15x-words.jpg?v=1" alt="1小时叠毛巾" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="RTC 对比" onclick="demoSelect(1)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(1);}"><img src="../videos/thumbs/demo-rtc-compare-v3.jpg?v=1" alt="RTC 对比" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="精细操控" onclick="demoSelect(2)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(2);}"><img src="../videos/thumbs/demo-fine-manipulation.jpg?v=1" alt="精细操控" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="CoT-1" onclick="demoSelect(3)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(3);}"><img src="../videos/thumbs/demo-output2.jpg?v=1" alt="CoT-1" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="CoT-2" onclick="demoSelect(4)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(4);}"><img src="../videos/thumbs/demo-output31.jpg?v=1" alt="CoT-2" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="CoT-3" onclick="demoSelect(5)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(5);}"><img src="../videos/thumbs/demo-cot-fruit.jpg?v=1" alt="CoT-3" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="高动态反应式控制" onclick="demoSelect(6)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(6);}"><img src="../videos/thumbs/demo-feishu-0401.jpg?v=1" alt="高动态反应式控制" loading="lazy" width="480" height="270" /></div>
       <div class="demo-thumb" role="button" tabindex="0" title="Tron2 双臂协作部署" onclick="demoSelect(7)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(7);}"><img src="../videos/thumbs/demo-feishu-0326a.jpg?v=1" alt="Tron2 双臂协作部署" loading="lazy" width="480" height="270" /></div>
       <div class="demo-thumb" role="button" tabindex="0" title="复杂因素环境" onclick="demoSelect(8)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(8);}"><img src="../videos/thumbs/demo-feishu-0326b.jpg?v=1" alt="复杂因素环境" loading="lazy" width="480" height="270" /></div>
     </div>
     <script>
     (function(){
       var demos=[
        {src:"../videos/demo-20260202_RA-BC_Aiming_15x-words.mp4",poster:"../videos/thumbs/demo-20260202_RA-BC_Aiming_15x-words.jpg",label:"1小时叠毛巾",desc:"叠毛巾任务展示了找取毛巾、对复杂毛巾进行展平、正确折叠、放置四个阶段，这里是持续一小时无失败的15倍速视频记录。"},
        {src:"../videos/demo-RTC-compare-v3.mp4",poster:"../videos/thumbs/demo-rtc-compare-v3.jpg",label:"RTC 对比",desc:"引导式 RTC 轨迹平滑对比演示。控制器通过 action-prefix guidance 约束去噪过程，降低相邻动作 chunk 之间的不连续性，从而提升真机实时控制的平滑性与稳定性。"},
       {src:"../videos/demo-fine-manipulation.mp4?v=2",poster:"../videos/thumbs/demo-fine-manipulation.jpg",label:"精细操控",desc:"亚厘米级精细操控任务：机器人依靠高分辨率视觉感知与精确动作预测，完成小物体的抓取、对准与插入等需要细粒度力位控制的操作。"},
        {src:"../videos/demo-output2.mp4?v=2",poster:"../videos/thumbs/demo-output2.jpg",label:"CoT-1",desc:"FluxVLA 支持 Chain-of-Thought 驱动的具身推理：模型在推理阶段生成中间语义描述，将视觉感知、语义推理与连续动作预测统一于端到端管线，实现可解释的闭环操控。"},
        {src:"../videos/demo-output31.mp4?v=2",poster:"../videos/thumbs/demo-output31.jpg",label:"CoT-2",desc:"展示 VLA 模型逐步推理与动作序列生成过程。模型接收多视角观测后，经思维链分解任务语义，输出连续动作 chunk，实现从高层语言指令到低层关节控制的端到端映射。"},
        {src:"../videos/demo-cot-fruit.mp4",poster:"../videos/thumbs/demo-cot-fruit.jpg",label:"CoT-3",desc:"新增水果场景 CoT 演示。策略在桌面杂乱环境下进行指令条件推理，并输出时序一致的动作 chunk，实现稳定的闭环操控执行。"},
       {src:"../videos/demo-feishu-0401.mp4?v=2",poster:"../videos/thumbs/demo-feishu-0401.jpg",label:"高动态反应式控制",desc:"高频闭环反应式控制演示：机器人在动态扰动下保持稳定的末端执行器轨迹，展现 VLA 策略在实时伺服频率下的鲁棒性与灵巧操控能力。"},
        {src:"../videos/demo-feishu-0326a.mp4?v=2",poster:"../videos/thumbs/demo-feishu-0326a.jpg",label:"Tron2 双臂协作部署",desc:"FluxVLA 训练的策略在 Tron2 双臂机器人上的零样本迁移部署。演示真实场景下衣物折叠任务的双臂协调规划与执行，体现框架从仿真到实机的可迁移性。",playbackRate:2},
        {src:"../videos/demo-feishu-0326b.mp4?v=2",poster:"../videos/thumbs/demo-feishu-0326b.jpg",label:"复杂因素环境",desc:"在复杂真实环境下的鲁棒操控——杂乱场景、多变光照与多样物体几何形状。VLA 策略无需针对特定任务微调，即可泛化应对多种环境因素，实现可靠的闭环控制。"}
       ];
       var N=demos.length, cur=0;
       var vid=document.getElementById("demo-main-video");
       function playVideo(idx){
         var rate=(demos[idx].playbackRate!=null)?demos[idx].playbackRate:1;
         if(demos[idx].poster) vid.poster=demos[idx].poster;
         vid.src=demos[idx].src;
         vid.load();
         vid.oncanplay=function(){
           vid.oncanplay=null;
           vid.playbackRate=rate;
           vid.play().catch(function(){});
         };
       }
       function switchTo(idx){
         playVideo(idx);
         document.getElementById("demo-desc-title").textContent=demos[idx].label;
         document.getElementById("demo-desc-text").textContent=demos[idx].desc;
         var thumbs=document.querySelectorAll(".demo-thumb");
         thumbs.forEach(function(el,i){ el.classList.toggle("active",i===idx); });
       }
       window.demoSelect=function(i){ cur=i; switchTo(i); };
       window.demoNav=function(d){ cur=(cur+d+N)%N; switchTo(cur); };
     })();
     </script>
   </div>

.. raw:: html

   <!-- ══ 课堂 ══ -->
   <div class="classroom-section">
     <div style="text-align:center;margin-bottom:1.2rem;">
       <span class="demo-section-text">课堂</span>
     </div>
     <div class="classroom-grid">
       <a href="md_source/tutorials/framework.html" class="classroom-card">
         <div class="classroom-card-img classroom-card-img--framework">
           <img src="_static/svg/framework-2.png" alt="FluxVLA 框架架构示意图" loading="lazy" width="480" height="270" />
         </div>
         <div class="classroom-card-body">
           <div class="classroom-card-title">框架架构总览</div>
           <div class="classroom-card-desc">深入解析 FluxVLA 代码分层设计与执行主链路，了解模型、数据、引擎各模块如何协同工作。</div>
         </div>
       </a>
       <a href="md_source/tutorials/config/index.html" class="classroom-card">
         <div class="classroom-card-img">
           <img src="_static/svg/config.jpg" alt="FluxVLA 配置指南" loading="lazy" width="480" height="270" />
         </div>
         <div class="classroom-card-body">
           <div class="classroom-card-title">Config Deep-Dive</div>
           <div class="classroom-card-desc">掌握模型、数据、训练、推理评测四大配置模块，灵活组合实验参数。</div>
         </div>
       </a>
       <a href="md_source/tutorials/private_model.html" class="classroom-card">
         <div class="classroom-card-img">
           <img src="_static/svg/custom-model-blocks.svg" alt="模块化积木组装自定义 VLA 模型" loading="lazy" width="480" height="270" />
         </div>
         <div class="classroom-card-body">
           <div class="classroom-card-title">添加自定义模型</div>
           <div class="classroom-card-desc">一步步注册并集成私有 VLA 模型到 FluxVLA 框架，快速开展实验。</div>
         </div>
       </a>
       <a href="md_source/tutorials/inference/index.html" class="classroom-card">
         <div class="classroom-card-img classroom-card-img--deploy">
           <img src="_static/svg/deplpy-card-image-1.png" alt="FluxVLA inference and deployment" loading="lazy" width="480" height="270" />
         </div>
         <div class="classroom-card-body">
           <div class="classroom-card-title">Inference Deployment</div>
           <div class="classroom-card-desc">Aloha、Tron2、UR3 真机部署全流程，从 Model 导出到实机 Inference。</div>
         </div>
       </a>
     </div>
   </div>

.. raw:: html

   <div id="project-overview" style="text-align:center;margin-bottom:1.2rem;">
     <span class="demo-section-text">项目简介</span>
   </div>
   <!-- ══ 流水线架构表 ══ -->
   <div class="pipeline-table">
     <div class="pipeline-col">
       <div class="pipeline-header">VLA 模型</div>
       <div class="pipeline-body">
         <div class="pipeline-item">OpenVLA</div>
         <div class="pipeline-item">LlavaVLA</div>
         <div class="pipeline-item">GR00T</div>
         <div class="pipeline-item">Pi0</div>
         <div class="pipeline-item">Pi0.5</div>
       </div>
     </div>
     <div class="pipeline-arrow">▸</div>
     <div class="pipeline-col">
       <div class="pipeline-header">Backbone</div>
       <div class="pipeline-body">
         <div class="pipeline-item">LLaMA / Gemma / Qwen</div>
         <div class="pipeline-item">DinoSigLIP</div>
         <div class="pipeline-item">PaliGemma</div>
         <div class="pipeline-item">QwenVL</div>
       </div>
     </div>
     <div class="pipeline-arrow">▸</div>
     <div class="pipeline-col">
       <div class="pipeline-header">Data</div>
       <div class="pipeline-body">
         <div class="pipeline-item">Parquet</div>
         <div class="pipeline-item">RLDS</div>
         <div class="pipeline-item">Multi-dataset Mixing</div>
       </div>
     </div>
     <div class="pipeline-arrow">▸</div>
     <div class="pipeline-col">
       <div class="pipeline-header">Training</div>
       <div class="pipeline-body">
         <div class="pipeline-item">FSDP / DDP</div>
         <div class="pipeline-item">LoRA</div>
         <div class="pipeline-item">AMP 混合精度</div>
         <div class="pipeline-item">检查点恢复</div>
         <div class="pipeline-item">自动后评估</div>
       </div>
     </div>
     <div class="pipeline-arrow">▸</div>
     <div class="pipeline-col">
       <div class="pipeline-header">评估与部署</div>
       <div class="pipeline-body">
         <div class="pipeline-item">多 GPU 评估</div>
         <div class="pipeline-item">LIBERO 基准</div>
         <div class="pipeline-item">Real-robot Inference</div>
         <div class="pipeline-item">RTC Guidance</div>
       </div>
     </div>
   </div>

.. rubric:: 亮点速览

**FluxVLA 的独特之处在于：**

**统一的模块化 VLA 主干：** 所有 Model 均继承 ``BaseVLA``——Vision Encoder、Language Encoder、向 LLM 嵌入空间的 Projection Layer 与 Action Prediction Head——因此可在 OpenVLA、LlavaVLA、GR00T、Pi0 与 Pi0.5 之间切换，而无需重写整套 Training 流程。

**骨干网络覆盖**

* **Language Model：** LLaMA、Gemma、Qwen 等系列。
* **视觉：** DinoSigLIP（DINO + SigLIP）。
* **视觉-语言：** PaliGemma、QwenVL。

**Data Format：** 原生支持 Parquet 与 RLDS Pipeline，以及面向异构 Data 的 *Multi-dataset Mixed Training*。

**FluxVLA 在规模上做到周全：**

**Distributed Training：** 面向大规模任务的 FSDP 与 DDP。

**实用 Training Stack：** LoRA、Mixed Precision（AMP）、Checkpoint Resume 与 Training 结束后的自动 Evaluation。

**从 Benchmark 到 Real-robot：** 多 GPU Evaluation、LIBERO（含无光线追踪环境，例如 A100）、Real-robot Inference Script，以及 *跳过加载完整 Pretrained Weight* 的 Inference Mode 以节省显存。

**FluxVLA 灵活且易用：**

**清晰的项目结构：** ``fluxvla/`` 涵盖 Model（VLA、Backbone、Head、Projector）、Dataset、Transform、Tokenizer、Engine、Optimizer 与 Collator；``configs/`` 按 Model Family 组织（``openvla``、``llava``、``gr00t``、``pi0``、``pi05``）；``scripts/`` 串联 Training、Evaluation 与 Real-robot Inference。

**端到端 Data 与 Training Flow：** 从 Parquet 或 RLDS Loading → Transform 与 Batch Assembly → Forward → Action Loss → Backward，配合可插拔 Runner（FSDP/DDP）以及 Standard Optimizer、Log 与 Checkpoint。

**成熟工具链：** PyTorch 2.6、Hugging Face Transformers 4.53.x、Flash Attention 2.5.x、用于 RLDS 的 TensorFlow，以及 LIBERO——适用于操作、多任务学习、迁移学习与 VLA 研究迭代。

**路线图展望：** 更多视觉/VLM 骨干与 VLA 方法、VLM 或思维链（CoT）数据训练、Isaac Sim 集成与更完善的日志能力。


.. toctree::
   :maxdepth: 4
   :caption: 目录:

--------------------------------------------

.. toctree::
  :maxdepth: 3
  :includehidden:
  :titlesonly:

  md_source/start/index

--------------------------------------------

.. toctree::
  :maxdepth: 3
  :includehidden:
  :titlesonly:

  md_source/tutorials/index

--------------------------------------------

.. toctree::
  :maxdepth: 3
  :includehidden:
  :titlesonly:

  md_source/examples/index

--------------------------------------------

.. toctree::
  :maxdepth: 3
  :includehidden:
  :titlesonly:

  md_source/courses/index

--------------------------------------------

.. toctree::
  :maxdepth: 2
  :includehidden:
  :titlesonly:

  md_source/apis/index

--------------------------------------------

.. toctree::
  :maxdepth: 1
  :includehidden:
  :titlesonly:

  FAQ <md_source/faq>