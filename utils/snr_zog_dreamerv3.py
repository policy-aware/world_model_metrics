try:
	# TODO: fix this nonsense and make everything relative importimport os, sys
	import os, sys
	import torch
	from external.tdmpc2.tdmpc2.common.math import log_std
	from common import math
except ImportError:
	print("TDMPC2 module not found")

def esnr(model, conf, init_obs, H=8, device="cuda:0"):
	model.model.train()

	A = conf.model.action_dim
	gamma = float(conf.model.rho)
	samples = int(conf.num_grad_samples)
	task = None

	init_obs = init_obs.clone().to(device).expand(samples, *init_obs.shape[1:])
	z = model.model.encode(init_obs, task)  # [S, z_dim]

	loc = torch.zeros(samples, H, A, device=device)
	std = torch.ones(samples, H, A, device=device)
	dist = torch.distributions.Normal(loc, std)

	acts = dist.sample().detach().requires_grad_(True)  # [S,H,A]

	# rollout to collect per-step rewards
	rewards = []
	z_t = z
	for t in range(H):
		r_logits = model.model.reward(z_t, acts[:, t, :], task)  # [S, ...]
		r_t = math.almost_two_hot_inv(r_logits, conf.model).squeeze(-1) # [S]
		rewards.append(r_t)
		z_t = model.model.next(z_t, acts[:, t, :], task)
	rewards = torch.stack(rewards, dim=1)  # [S,H]

	t_idx = torch.arange(H, device=device).view(1, H)
	disc = (gamma ** t_idx).expand(samples, H)
	weights = (disc * rewards).detach()
	score = -(acts - loc) / (std * std)

	grads = weights.unsqueeze(-1) * score # [S,H,A]

	grads = grads.reshape(samples, -1) # [S, H*A]
	grad_mean = grads.mean(dim=0)
	grad_std = grads.std(dim=0)  
	snrs = grad_mean**2 / (grad_std**2 + 1e-8)

	# Logging
	snr_scalar = snrs.mean().item()
	var_scalar = grad_std.mean().item()
	mu_scalar = grad_mean.norm(p=2).item()


	return {
		"pi_snr": snr_scalar,
		"pi_var": var_scalar,
		"pi_mu": mu_scalar,
	}