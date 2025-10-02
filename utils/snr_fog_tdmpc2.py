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
	task = None
	gamma = float(conf.model.rho)
	samples = conf.num_grad_samples

	grads = []

	init_z = model.model.encode(init_obs.clone(), task)  # [1, z_dim]

	for _ in range(samples):
		actions = torch.randn(H, 1, A, device=device).requires_grad_(True) # [H, 1, A]

		z = init_z.clone()
		J = torch.zeros((), device=device)
		disc = torch.ones((), device=device)

		for t in range(H):
			r_logits = model.model.reward(z, actions[t], task)
			r = math.almost_two_hot_inv(r_logits, conf.model).squeeze(-1)
			J = J + disc * r

			z = model.model.next(z, actions[t], task)
			disc = disc * gamma

		# a_end, _ = model.model.pi(z, task)
		# Q = model.model.Q(z, a_end, task, return_type='avg').squeeze(-1)
		# J = J + disc * Q

		g = torch.autograd.grad(J.sum(), actions, create_graph=False)[0].reshape(-1)  # [H*A]
		grads.append(g.detach())

	grads = torch.stack(grads, dim=0) # [S, H*A]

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
