Tutorials
=========

This section is designed for developers who want to gain a deeper understanding of and extend **FluxVLA**. The tutorials are organized in a "big picture first, then modules, then scenarios" order to help you quickly build a comprehensive understanding from configuration to training and inference deployment.

Recommended reading path:

1. **Start with the overall architecture**: Understand the code layering and main execution chain.
2. **Then explore the core modules**: Master the extension methods for configuration, models, modules, engines, and data configuration.
3. **Finally, review inference in practice**: Complete hands-on deployment with specific robot platforms.

Tutorial Contents
--------------------

- :doc:`framework`: FluxVLA code architecture overview and reading entry point.
- :doc:`config/index`: Configuration system in detail (model, data, training, evaluation).
- :doc:`private_model`: How to add a custom model.
- :doc:`private_module`: How to add a custom module and register it with the framework.
- :doc:`private_engine`: How to extend training/evaluation engines.
- :doc:`private_dataset_config`: Dataset and data configuration extension guide.
- :doc:`inference/index`: Inference tutorials for different robot platforms.

.. toctree::
   :maxdepth: 2

   framework
   config/index
   private_model
   private_module
   private_engine
   private_dataset_config
   inference/index
