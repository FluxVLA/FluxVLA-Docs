.. FluxVLA documentation master file, created by
   sphinx-quickstart on Thu Dec 11 12:07:00 2025.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

FluxVLA Engine Documentation
=============================

.. image:: _static/svg/fluxvla.png
   :width: 900px
   :align: center
   :class: logo-svg

.. raw:: html

   <h1 class="welcome-below-logo" style="text-align: center;"><strong>Welcome to FluxVLA!</strong></h1>

**FluxVLA Engine** is a full-stack, end-to-end engineering platform for deploying embodied intelligence applications. Built on the core design principles of unified configuration, standardized interfaces, module decoupling, and deployability, it creates a complete engineering loop from data to real-device deployment. With the goal of providing a standardized industry–academia–research foundation, it significantly lowers the engineering barrier for VLA research and development.

.. raw:: html

   <!-- ══ Core Modules ══ -->
   <div class="core-modules-section">
     <div style="text-align:center;margin-bottom:1.2rem;">
       <span class="demo-section-text">Core Modules</span>
     </div>
     <div class="core-modules-cluster">
       <div class="core-modules-subrow">
         <a href="md_source/tutorials/framework.html" class="core-module-card core-module-card--featured">
           <div class="core-module-visual">
             <span class="core-module-label">All-in-One Configuration</span>
             <span class="core-module-desc">Single configuration surface — switch between training, evaluation, and deployment in one click.</span>
           </div>
         </a>
         <a href="md_source/start/vla.html" class="core-module-card">
           <div class="core-module-visual">
             <span class="core-module-label">Modular Training</span>
             <span class="core-module-desc">Composable, block-style VLA assembly — scale out with FSDP / DDP multi-node multi-GPU</span>
           </div>
         </a>
         <a href="md_source/tutorials/inference/triton_inference.html" class="core-module-card">
           <div class="core-module-visual">
             <span class="core-module-label core-module-label-stacked">
               <span class="core-module-l1">Flash</span>
               <span class="core-module-l2">Fused Kernels</span>
             </span>
             <span class="core-module-desc">Fused GPU kernels and graph-friendly inference paths for high-throughput, low-latency robot foundation models</span>
           </div>
         </a>
         <a href="md_source/tutorials/inference/rtc.html" class="core-module-card">
           <div class="core-module-visual">
             <span class="core-module-label">Guided Trajectory Smoothing</span>
             <span class="core-module-desc">Constrains the denoising process with known action prefixes, reducing inconsistencies between adjacent action chunks for smoother real-time control</span>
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
          <video id="demo-main-video" poster="videos/thumbs/demo-20260202_RA-BC_Aiming_15x-words.jpg" muted loop playsinline controls preload="none"></video>
         </div>
         <div class="demo-desc-panel" id="demo-desc">
          <div class="demo-desc-title" id="demo-desc-title">1-Hour Towel Folding</div>
          <div class="demo-desc-text" id="demo-desc-text">The towel-folding task demonstrates four stages — retrieving the towel, flattening a crumpled towel, folding it correctly, and placing it — captured in a 15× speed recording of one continuous hour with zero failures.</div>
         </div>
       </div>
       <button onclick="demoNav(1)" class="demo-arrow demo-arrow-right" aria-label="Next">
         <svg width="28" height="28" viewBox="0 0 24 24" fill="currentColor"><path d="M8.59 16.59L10 18l6-6-6-6-1.41 1.41L13.17 12z"/></svg>
       </button>
     </div>
     <!-- Thumbnail strip -->
     <div class="demo-thumb-strip">
      <div class="demo-thumb active" role="button" tabindex="0" title="1-Hour Towel Folding" onclick="demoSelect(0)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(0);}"><img src="videos/thumbs/demo-20260202_RA-BC_Aiming_15x-words.jpg?v=1" alt="1-Hour Towel Folding" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="RTC Comparison" onclick="demoSelect(1)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(1);}"><img src="videos/thumbs/demo-rtc-compare-v3.jpg?v=1" alt="RTC Comparison" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="Fine-Grained Manipulation" onclick="demoSelect(2)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(2);}"><img src="videos/thumbs/demo-fine-manipulation.jpg?v=1" alt="Fine-Grained Manipulation" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="CoT-1" onclick="demoSelect(3)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(3);}"><img src="videos/thumbs/demo-output2.jpg?v=1" alt="CoT-1" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="CoT-2" onclick="demoSelect(4)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(4);}"><img src="videos/thumbs/demo-output31.jpg?v=1" alt="CoT-2" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="CoT-3" onclick="demoSelect(5)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(5);}"><img src="videos/thumbs/demo-cot-fruit.jpg?v=1" alt="CoT-3" loading="lazy" width="480" height="270" /></div>
      <div class="demo-thumb" role="button" tabindex="0" title="High-Frequency Reactive Control" onclick="demoSelect(6)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(6);}"><img src="videos/thumbs/demo-feishu-0401.jpg?v=1" alt="High-Frequency Reactive Control" loading="lazy" width="480" height="270" /></div>
       <div class="demo-thumb" role="button" tabindex="0" title="Tron2 Bimanual Deployment" onclick="demoSelect(7)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(7);}"><img src="videos/thumbs/demo-feishu-0326a.jpg?v=1" alt="Tron2 Bimanual Deployment" loading="lazy" width="480" height="270" /></div>
       <div class="demo-thumb" role="button" tabindex="0" title="Complex Environment Manipulation" onclick="demoSelect(8)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();demoSelect(8);}"><img src="videos/thumbs/demo-feishu-0326b.jpg?v=1" alt="Complex Environment Manipulation" loading="lazy" width="480" height="270" /></div>
     </div>
     <script>
     (function(){
       var demos=[
        {src:"videos/demo-20260202_RA-BC_Aiming_15x-words.mp4",poster:"videos/thumbs/demo-20260202_RA-BC_Aiming_15x-words.jpg",label:"1-Hour Towel Folding",desc:"The towel-folding task demonstrates four stages — retrieving the towel, flattening a crumpled towel, folding it correctly, and placing it — captured in a 15× speed recording of one continuous hour with zero failures."},
        {src:"videos/demo-RTC-compare-v3.mp4",poster:"videos/thumbs/demo-rtc-compare-v3.jpg",label:"RTC Comparison",desc:"Comparative demonstration of guided RTC trajectory smoothing. The controller constrains denoising with action-prefix guidance to reduce inter-chunk discontinuity, yielding smoother and more stable real-time robot control."},
        {src:"videos/demo-fine-manipulation.mp4?v=2",poster:"videos/thumbs/demo-fine-manipulation.jpg",label:"Fine-Grained Manipulation",desc:"Sub-centimeter precision manipulation: the robot relies on high-resolution visual perception and accurate action prediction to perform small-object grasping, alignment, and insertion — tasks demanding fine-grained force-position control."},
        {src:"videos/demo-output2.mp4?v=2",poster:"videos/thumbs/demo-output2.jpg",label:"CoT-1",desc:"FluxVLA's Chain-of-Thought embodied reasoning: the model generates intermediate semantic descriptions at inference time, unifying visual perception, semantic reasoning, and continuous action prediction in a single end-to-end pipeline for interpretable closed-loop manipulation."},
        {src:"videos/demo-output31.mp4?v=2",poster:"videos/thumbs/demo-output31.jpg",label:"CoT-2",desc:"Step-by-step reasoning and action sequence generation by the VLA model. Given multi-view observations, the model decomposes task semantics via chain-of-thought and outputs continuous action chunks, achieving end-to-end mapping from high-level language instructions to low-level joint commands."},
        {src:"videos/demo-cot-fruit.mp4",poster:"videos/thumbs/demo-cot-fruit.jpg",label:"CoT-3",desc:"Additional CoT benchmark on fruit-object manipulation. The policy performs instruction-conditioned reasoning over cluttered tabletop observations and outputs temporally consistent action chunks for stable closed-loop execution."},
        {src:"videos/demo-feishu-0401.mp4?v=2",poster:"videos/thumbs/demo-feishu-0401.jpg",label:"High-Frequency Reactive Control",desc:"High-frequency closed-loop reactive control: the robot maintains stable end-effector trajectories under dynamic perturbations, demonstrating the robustness and dexterous manipulation capability of VLA policies at real-time servo rates."},
        {src:"videos/demo-feishu-0326a.mp4?v=2",poster:"videos/thumbs/demo-feishu-0326a.jpg",label:"Tron2 Bimanual Deployment",desc:"Zero-shot transfer deployment of a FluxVLA-trained policy on the Tron2 bimanual robot. Demonstrates coordinated dual-arm planning and execution for real-world cloth folding, highlighting the framework's sim-to-real transferability.",playbackRate:2},
        {src:"videos/demo-feishu-0326b.mp4?v=2",poster:"videos/thumbs/demo-feishu-0326b.jpg",label:"Complex Environment Manipulation",desc:"Robust manipulation under complex real-world conditions — cluttered scenes, variable lighting, and diverse object geometries. The VLA policy generalizes across environmental factors, demonstrating reliable closed-loop control without task-specific fine-tuning."}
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

   <!-- ══ Classroom ══ -->
   <div class="classroom-section">
     <div style="text-align:center;margin-bottom:1.2rem;">
       <span class="demo-section-text">Classroom</span>
     </div>
     <div class="classroom-grid">
       <a href="md_source/tutorials/framework.html" class="classroom-card">
         <div class="classroom-card-img classroom-card-img--framework">
           <img src="_static/svg/framework-2.png" alt="FluxVLA architecture overview diagram" loading="lazy" width="480" height="270" />
         </div>
         <div class="classroom-card-body">
           <div class="classroom-card-title">Architecture Overview</div>
           <div class="classroom-card-desc">Deep dive into FluxVLA's layered design and execution pipeline — how models, data, and engines work together.</div>
         </div>
       </a>
       <a href="md_source/tutorials/config/index.html" class="classroom-card">
         <div class="classroom-card-img">
           <img src="_static/svg/config.jpg" alt="FluxVLA config guide illustration" loading="lazy" width="480" height="270" />
         </div>
         <div class="classroom-card-body">
           <div class="classroom-card-title">Config Deep-Dive</div>
           <div class="classroom-card-desc">Master the four config modules — model, data, training, and inference — to flexibly compose experiments.</div>
         </div>
       </a>
       <a href="md_source/tutorials/private_model.html" class="classroom-card">
         <div class="classroom-card-img">
           <img src="_static/svg/custom-model-blocks.svg" alt="Modular building blocks for custom VLA model assembly" loading="lazy" width="480" height="270" />
         </div>
         <div class="classroom-card-body">
           <div class="classroom-card-title">Add Custom Models</div>
           <div class="classroom-card-desc">Step-by-step guide to register and integrate your own VLA model into the FluxVLA framework.</div>
         </div>
       </a>
       <a href="md_source/tutorials/inference/index.html" class="classroom-card">
         <div class="classroom-card-img classroom-card-img--deploy">
           <img src="_static/svg/deplpy-card-image-1.png" alt="FluxVLA inference and deployment" loading="lazy" width="480" height="270" />
         </div>
         <div class="classroom-card-body">
           <div class="classroom-card-title">Inference Deployment</div>
           <div class="classroom-card-desc">End-to-end real-robot deployment for Aloha, Tron2, and UR3 — from model export to on-device inference.</div>
         </div>
       </a>
     </div>
   </div>

.. raw:: html

   <div id="project-overview" style="text-align:center;margin-bottom:1.2rem;">
     <span class="demo-section-text">Project Overview</span>
   </div>
   <!-- ══ Pipeline Architecture Table ══ -->
   <div class="pipeline-table">
     <div class="pipeline-col">
       <div class="pipeline-header">VLA Models</div>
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
       <div class="pipeline-header">Backbones</div>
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
         <div class="pipeline-item">Multi-Dataset Mix</div>
       </div>
     </div>
     <div class="pipeline-arrow">▸</div>
     <div class="pipeline-col">
       <div class="pipeline-header">Training</div>
       <div class="pipeline-body">
         <div class="pipeline-item">FSDP / DDP</div>
         <div class="pipeline-item">LoRA</div>
         <div class="pipeline-item">AMP</div>
         <div class="pipeline-item">Checkpoint Resume</div>
         <div class="pipeline-item">Auto Post-Eval</div>
       </div>
     </div>
     <div class="pipeline-arrow">▸</div>
     <div class="pipeline-col">
       <div class="pipeline-header">Eval & Deploy</div>
       <div class="pipeline-body">
         <div class="pipeline-item">Multi-GPU Eval</div>
         <div class="pipeline-item">LIBERO Benchmark</div>
         <div class="pipeline-item">Real-Robot Inference</div>
         <div class="pipeline-item">RTC Guidance</div>
       </div>
     </div>
   </div>

.. rubric:: Highlights

**FluxVLA is unique with:**

**One modular VLA spine:** all models inherit from ``BaseVLA``—vision encoder, language encoder, projection into the LLM space, and an action head—so you can swap OpenVLA, LlavaVLA, GR00T, Pi0, and Pi0.5 without rewriting the training story.

**Backbone breadth**

* **LLMs:** LLaMA, Gemma, and Qwen families.
* **Vision:** DinoSigLIP (DINO + SigLIP).
* **VLMs:** PaliGemma and QwenVL.

**Dataset breadth:** first-class Parquet and RLDS pipelines plus multi-dataset mixed training for heterogeneous data.

**FluxVLA is complete at scale with:**

**Distributed training:** FSDP and DDP for large-scale runs.

**Practical training stack:** LoRA, AMP, checkpoint resumption, and automatic post-training evaluation.

**From benchmarks to real robots:** multi-GPU evaluation, LIBERO (including setups without ray tracing, e.g. A100), real-robot inference scripts, and an inference mode that skips loading full pretrained weights to save memory.

**FluxVLA is flexible and easy to use with:**

**Clear project layout:** ``fluxvla/`` holds models (VLAs, backbones, heads, projectors), datasets, transforms, tokenizers, engines, optimizers, and collators; ``configs/`` is organized by family (``openvla``, ``llava``, ``gr00t``, ``pi0``, ``pi05``); ``scripts/`` wires train, eval, and real-robot inference.

**End-to-end data and training flow:** load Parquet or RLDS → transform and collate → forward → action loss → backprop, with pluggable runners (FSDP/DDP) and standard optimizers and logging/checkpointing.

**Proven tooling:** PyTorch 2.6, Hugging Face Transformers 4.53.x, Flash Attention 2.5.x, TensorFlow for RLDS, and LIBERO—suited to manipulation, multi-task learning, transfer learning, and VLA research iteration.

**Forward-looking roadmap:** more vision/VLM backbones and VLA methods, VLM or chain-of-thought data training, Isaac Sim integration, and richer logging.


.. toctree::
   :maxdepth: 4
   :caption: Contents:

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
