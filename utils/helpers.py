import os, sys
from pathlib import Path
import pandas as pd

def save_metrics_to_csv(horizon_metrics_data, metric_names, save_dir, horizon):
	"""
	Save horizon metrics data to a simple CSV file.
	
	Args:
		horizon_metrics_data: Dict with structure {metric: {H: [values_per_env_seed]}}
		metric_names: List of metric names to include
		save_dir: Directory to save the CSV file
		horizon: The horizon value (H)
	"""
	records = []
	
	# Get the number of environment seeds from the first metric
	first_metric = metric_names[0]
	num_env_seeds = len(horizon_metrics_data[first_metric][horizon])
	
	for env_seed in range(num_env_seeds):
		record = {
			"H": horizon,
			"env_seed": env_seed,
		}
		for metric in metric_names:
			record[metric] = horizon_metrics_data[metric][horizon][env_seed]
		records.append(record)
	
	df = pd.DataFrame(records)
	out_csv = os.path.join(save_dir, "metrics.csv")
	df.to_csv(out_csv, index=False)
	print(f"Saved metrics to {out_csv}")
