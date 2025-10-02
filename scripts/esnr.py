import os, sys
import hydra
from hydra.utils import instantiate
from utils.helpers import save_metrics_to_csv

@hydra.main(config_name="config", config_path="conf", version_base="1.1")
def main(cfg):

	# create save directory
	if os.path.exists(cfg.dir_name):
		raise Exception(f"Directory {cfg.dir_name} already exists. Please remove it or choose a different directory.")
	os.makedirs(cfg.dir_name, exist_ok=True)

	# prepare metrics data structure
	horizon_metrics_data = {metric: {} for metric in cfg.metric_names}
	for metric in cfg.metric_names:
		horizon_metrics_data[metric] = {H: []}

	checkpoint_current = None
	model = None
	H = cfg.horizon

	# collect SNR across different observations
	for env_seed in range(cfg.num_env_seeds):
		init_obs = None
						
		out = instantiate(
			cfg.metric,
			model=model,
			conf=cfg,
			init_obs=init_obs,
			H=H,
			device=cfg.device,
		)

		for metric in cfg.metric_names:
			horizon_metrics_data[metric][H].append(out[metric])

	# Save metrics to CSV
	save_metrics_to_csv(horizon_metrics_data, cfg.metric_names, cfg.dir_name, H)

	print("Finished computing ESNR and variance for all variants and horizons.")

if __name__ == "__main__":
	main()