try:
	import torch
	import hydra
except ImportError:
	raise ImportError("Try running in DINOWM conda environment")

def esnr(
	model,
	conf,
	objective,
	H,
	init_obs,
	goal_obs,
	device,
):
	A = 4  # NOTE: hardcoded for deformable tasks
	N = conf.num_samples
	max_std = 1
	objective_fn = hydra.utils.call(
		objective
	)
	# def l1(a, b):
	# 	return torch.mean(torch.abs(a - b), dim=-1)
	import time
	start_time = time.time()
	
	grads = []  # list of [H*A] mean updates (pseudo-grads)

	# Sample a random trajectory to get initial and goal states
	# For now use random states instead of sampling from environment
	# encode_obs expects: (b, t, 3, img_size, img_size) 
	obs_0 = init_obs["visual"][None, None].to(device)  # Assuming image input size [batch, timesteps, channels, height, width]
	proprio_0 = torch.zeros(1, 1, 1).to(device)  # [batch, timesteps, proprio_dim]
	obs_g = goal_obs["visual"][None, None].to(device)  # Goal state [batch, timesteps, channels, height, width]
	proprio_g = torch.zeros(1, 1, 1).to(device)  # [batch, timesteps, proprio_dim]

	# Repeat for MPPI grad samples
	obs_0 = obs_0.clone().repeat(N, 1, 1, 1, 1)
	proprio_0 = proprio_0.clone().repeat(N, 1, 1)
	obs_g = obs_g.clone().repeat(N, 1, 1, 1, 1)
	proprio_g = proprio_g.clone().repeat(N, 1, 1)

	z_g = model.encode_obs({"visual": obs_g, "proprio": proprio_g})

	sigma = torch.full((H, A), max_std, device=device)  # diag std
	mu = torch.zeros(H, A, device=device)
	eps = torch.randn(N, H, A, device=device)
	actions = mu.unsqueeze(0) + sigma.unsqueeze(0) * eps # [N,H,A]

	# Prepare initial observation dict
	obs_0_dict = {
		"visual": obs_0.clone(),  # Already has time dim [K, 1, C, H, W]
		"proprio": proprio_0.clone()  # Already has time dim [K, 1, proprio_dim]
	}

	z_obses, z = model.rollout(obs_0_dict, actions)
	

	# x = z_obses["visual"][:, -1].flatten(1)
	# y = z_g["visual"].squeeze(1).flatten(1)
	# value = -1 * l1(x, y)

	value = -1 * objective_fn(z_obses, z_g)
	value = torch.nan_to_num(value, nan=-1e10, posinf=-1e10, neginf=-1e10)

	if conf.topk:
		elite_idxs = torch.topk(value, conf.topk, largest=True, sorted=False).indices
		value = value.index_select(0, elite_idxs)
		actions = actions[elite_idxs, :, :]  # [H, E, A]

	vmax = value.max()
	w = torch.softmax((value - vmax), dim=0) # NOTE: include temperature?
	w = w.view(-1, 1, 1)

	# CEM
	w = torch.ones(w.shape, device=w.device)

	grads = w * actions
	grads = grads.permute(1, 0, 2).reshape(-1, H * A)  # [K, H*A]
	
	grad_mean = grads.mean(dim=0)
	grad_std = grads.std(dim=0)  
	snrs = grad_mean**2 / (grad_std**2 + 1e-8)

	# Logging
	snr_scalar = snrs.mean().item()
	var_scalar = grad_std.mean().item()
	mu_scalar = grad_mean.norm(p=2).item()
	
	print(f"ESNR calc time: {time.time() - start_time:.2f}s over {N} samples")
	return {
		"pi_snr": snr_scalar,
		"pi_var": var_scalar,
		"pi_mu": mu_scalar,
	}