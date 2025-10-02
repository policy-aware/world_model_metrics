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
	N = conf.model.num_samples
	E = conf.model.num_elites
	S = conf.num_grad_samples
	temp = conf.model.temperature
	gamma = float(conf.model.rho)
	sigma = torch.full((H, A), float(conf.model.max_std), device=device)  # diag std
	mu = torch.zeros(H, A, device=device)  # treat μ as “actions” param

	def rollout_return(actions_pop):  # a_pop: [N,H,A]
		init_b = init_obs.to(device).expand(N, *init_obs.shape[1:])
		z = model.model.encode(init_b, task=None)               # [N, z]
		J = torch.zeros(N, device=device); disc = torch.ones(N, device=device)
		for t in range(H):
			r_logits = model.model.reward(z, actions_pop[:, t, :], task=None)
			r_t = math.almost_two_hot_inv(r_logits, conf.model).squeeze(-1)  # [N]
			J = J + disc * r_t
			z = model.model.next(z, actions_pop[:, t, :], task=None)
			disc = disc * gamma
		# optional bootstrap (keep on/off consistent with FoG):
		# a_end, _ = model.model.pi(z, task=None)
		# Q = model.model.Q(z, a_end, task=None, return_type='avg').squeeze(-1)
		# J = J + disc * Q
		return J  # [N]

	grads = []
	with torch.no_grad():
		for _ in range(S):
			eps = torch.randn(N, H, A, device=device)
			actions = mu.unsqueeze(0) + sigma.unsqueeze(0) * eps # [N,H,A]
			J = rollout_return(actions) # [N]
	
			if E:
				elite_idxs = torch.topk(J, E, largest=True, sorted=False).indices
				J = J.index_select(0, elite_idxs)
				actions = actions[elite_idxs, :, :] # [E, H, A]
	
			w = torch.softmax(temp * (J - J.max()), dim=0) # [N]
			# g_mu = (w.view(N, 1, 1) * (actions)).sum(dim=0) / (sigma * sigma) # [H,A]
			grad = (w.view(E, 1, 1) * (actions)).sum(dim=0) # [H,A]

			grads.append(grad.reshape(H * A))  # [H*A]

	grads = torch.stack(grads, dim=0) # [S, H*A]

	grad_mean = grads.mean(dim=0)
	grad_std = grads.std(dim=0)  
	snrs = grad_mean**2 / (grad_std**2 + 1e-8)

	# Logging
	snr_scalar = snrs.mean().item()
	var_scalar = grad_std.mean().item()
	mu_scalar = grad_mean.norm(p=2).item()

	return {"pi_snr": snr_scalar, "pi_var": var_scalar, "pi_mu": mu_scalar}