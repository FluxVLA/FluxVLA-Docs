API Reference
==============

This section provides a detailed introduction to the core API interfaces in **FluxVLA**, enabling users to gain an in-depth understanding of the framework's API design and usage.
These APIs represent the key abstractions exposed to users, designed to simplify the complex data flows involved in VLA model training, inference, and deployment, allowing users to focus on high-level interfaces without concerning themselves with underlying implementation details.

This API documentation is organized around four primary axes: training, evaluation, inference, and configuration. It is recommended to begin with :doc:`overview` before proceeding to the relevant topic-specific sections.

The following entry points provide quick navigation:

- General conventions and parameter specifications: :doc:`common_conventions`
- Training and evaluation script parameters: :doc:`train_eval_scripts`
- Model interfaces and extension points: :doc:`model_interfaces`
- Dataset interfaces and data flow: :doc:`dataset_interfaces`
- Inference and deployment interfaces: :doc:`inference_interfaces`
- Configuration field reference: :doc:`config_schema`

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
