# API Overview

This section serves as the navigation hub for the FluxVLA API Reference, covering the following areas:

- Training interfaces (`scripts/train.sh` and training configuration)
- Evaluation interfaces (`scripts/eval.sh` and evaluation configuration)
- Inference interfaces (Runner, Operator, and data processing for real-robot and simulation deployment)
- Configuration interfaces (`model`, `train_dataloader`, `runner`, `inference`, `eval`)

## What Do You Want to Do?

### Train a Model

- Start with the training entry point and parameters: [`train_eval_scripts`](./train_eval_scripts.md)
- Then refer to the quick-start training guide: [`../start/vla.md`](../start/vla.md)
- For private datasets: [`../tutorials/private_dataset_config.md`](../tutorials/private_dataset_config.md)

### Evaluate a Model

- Start with the evaluation entry point and parameters: [`train_eval_scripts`](./train_eval_scripts.md)
- Then refer to the quick-start evaluation guide: [`../start/vla-eval.md`](../start/vla-eval.md)

### Deploy for Inference

- Start with the inference interface overview: [`inference_interfaces`](./inference_interfaces.md)
- Then refer to the platform deployment tutorial: [`../tutorials/inference/index.rst`](../tutorials/inference/index.rst)

### Modify Configuration

- Start with the configuration field index: [`config_schema`](./config_schema.md)
- Then refer to the complete configuration tutorial: [`../tutorials/config/index`](../tutorials/config/index.rst)

## Reference Structure

- [General Conventions](./common_conventions.md): Parameter notation, path and naming conventions, input/output field conventions
- [Training/Evaluation Script Interfaces](./train_eval_scripts.md): Command entry points, positional arguments, environment variables, common override methods
- [Model Interfaces](./model_interfaces.md): Model components, registration mechanism, configuration integration
- [Dataset Interfaces](./dataset_interfaces.md): Data structures, field mappings, transform pipelines
- [Inference Interfaces](./inference_interfaces.md): Runner/Operator, platform deployment entry points
- [Configuration Schema](./config_schema.md): Key top-level configuration keys and common fields

## Related Resources

- Quick Start: [`../start/index.rst`](../start/index.rst)
- Advanced Tutorials: [`../tutorials/index.rst`](../tutorials/index.rst)
- FAQ: [`../faq.md`](../faq.md)
