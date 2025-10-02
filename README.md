# World Model Metrics

**This is the official implementation of the paper "Towards Policy-Aware World Models"**

📄 **Paper Website**: [https://policy-aware.github.io/paper-anon/](https://policy-aware.github.io/paper-anon/)

This repository provides tools for computing Expected Signal-to-Noise Ratio (ESNR) of policy gradients, which serves as a reliable training-time metric for downstream policy performance in world models. ESNR provides a handle on the world model's "policy awareness" - how well a policy can learn from a model - and can be computed on-the-fly with minimal overhead without requiring a trained policy. The main script `esnr.py` allows you to evaluate world model policy awareness across various configurations and environments.

## Overview

The primary use case is to extract ESNR measurements from different world models to assess their quality and performance. The system supports various world models and planning methods, with configurable parameters for comprehensive evaluation.

## Usage

### Basic Usage

Run the ESNR evaluation with default configuration:

```bash
cd scripts
python esnr.py
```

### Configuration Parameters

The system uses Hydra for configuration management. You can override parameters either by editing `conf/config.yaml` or using command-line arguments.

#### Core Parameters

- **`horizon`** (default: 3): Planning horizon length for evaluation
- **`num_env_seeds`** (default: 1000): Number of environment seeds to sample across
- **`device`** (default: cuda:0): Device to run computations on
- **`dir_name`** (default: results): Directory where results CSV will be saved

#### Online Planning Parameters

Required when using planning-based metrics:

- **`num_samples`** (default: 100): Number of samples for online planning
- **`topk`** (default: 30): Top-k samples to consider (set to None to disable)
- **`num_grad_samples`** (default: 100): Number of gradient samples

#### Metric Configuration

- **`metric_names`** (default: ["pi_snr", "pi_var", "pi_mu"]): List of metrics to compute and save
  - Ensure this aligns with what your chosen metric function returns
  - Common metrics: pi_snr (policy SNR), pi_var (policy variance), pi_mu (policy mean)

#### Model and Method Selection

The system uses Hydra's composition pattern with three main components:

- **`metric`**: Specifies the evaluation method (defaults to `snr_fog_tdmpc2`)
  - Available options: `snr_cem_dinowm`, `snr_cem_tdmpc2`, `snr_cem_vjepa2`, `snr_fog_tdmpc2`, `snr_zog_tdmpc2`
  
- **`model`**: Specifies the world model configuration (defaults to `tdmpc2`)
  - Available options: `dinowm`, `dreamerv3`, `tdmpc2`, `vjepa2`
  
- **`checkpoints`**: Optional checkpoint configuration (defaults to `placeholder`)
  - Use this to specify model checkpoint paths if needed

### Example Commands

#### Basic ESNR evaluation with custom horizon:
```bash
python esnr.py horizon=5
```

#### Change world model and evaluation method:
```bash
python esnr.py model=dreamerv3 metric=snr_cem_dinowm
```

#### Modify online planning parameters:
```bash
python esnr.py num_samples=200 topk=50 horizon=10
```

#### Custom output directory and environment seeds:
```bash
python esnr.py dir_name=my_results num_env_seeds=500
```

#### Multiple parameter override:
```bash
python esnr.py model=vjepa2 metric=snr_cem_vjepa2 horizon=7 num_env_seeds=2000 dir_name=vjepa2_results
```

## Output

The script generates a CSV file named `metrics.csv` in the specified directory (`dir_name`). The CSV contains:

- **H**: Horizon value used
- **env_seed**: Environment seed identifier (main distinguisher between runs)
- **[metric_names]**: All specified metrics (e.g., pi_snr, pi_var, pi_mu)

## Configuration Structure

The configuration system automatically handles:
- Loading the appropriate metric computation function based on your `metric` choice
- Setting up the correct world model configuration via the `model` parameter  
- Managing checkpoint paths through the `checkpoints` configuration
- Ensuring all parameters are properly passed to the evaluation functions

This modular approach allows easy experimentation with different combinations of world models, evaluation methods, and parameters without manual code changes.