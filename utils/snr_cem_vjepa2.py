try:
	import torch
	import torch.nn.functional as F
except ImportError:
	raise ImportError("Please switch to VJEPA2 conda environment to run this script.")

def esnr(
	encoder,
	predictor,
	args,
	conf, 
	H,
	init_obs,
	init_state,
	goal_obs,
	device,
):

	import time
	start_time = time.time()
	cfgs_model = args.get("model")
	use_activation_checkpointing = cfgs_model.get("use_activation_checkpointing", False)
	model_name = cfgs_model.get("model_name")
	pred_depth = cfgs_model.get("pred_depth")
	pred_num_heads = cfgs_model.get("pred_num_heads", None)
	pred_embed_dim = cfgs_model.get("pred_embed_dim")
	pred_is_frame_causal = cfgs_model.get("pred_is_frame_causal", True)
	uniform_power = cfgs_model.get("uniform_power", False)
	use_rope = cfgs_model.get("use_rope", False)
	use_silu = cfgs_model.get("use_silu", False)
	use_pred_silu = cfgs_model.get("use_pred_silu", False)
	wide_silu = cfgs_model.get("wide_silu", True)
	use_extrinsics = cfgs_model.get("use_extrinsics", False)

	cfgs_data = args.get("data")
	tubelet_size = cfgs_data.get("tubelet_size")
	crop_size = cfgs_data.get("crop_size", 256)
	patch_size = cfgs_data.get("patch_size")
	dataset_fpcs = cfgs_data.get("dataset_fpcs")
	max_num_frames = max(dataset_fpcs)

	cfgs_meta = args.get("meta")
	use_sdpa = cfgs_meta.get("use_sdpa", False)

	cfgs_loss = args.get("loss")
	normalize_reps = cfgs_loss.get("normalize_reps")
	auto_steps = min(cfgs_loss.get("auto_steps", 1), max_num_frames)
	tokens_per_frame = int((crop_size // patch_size) ** 2)

	def forward_target(c, normalize_reps=True):
		B, C, T, H, W = c.size()
		c = c.permute(0, 2, 1, 3, 4).flatten(0, 1).unsqueeze(2).repeat(1, 1, 2, 1, 1)
		h = encoder(c)
		h = h.view(B, T, -1, h.size(-1)).flatten(1, 2)
		if normalize_reps:
			h = F.layer_norm(h, (h.size(-1),))
		return h
	
	def step_predictor(_z, _a, _s):
		_z = predictor(_z, _a, _s)[:, -tokens_per_frame:]
		if normalize_reps:
			_z = F.layer_norm(_z, (_z.size(-1),))
		return _z, _s

	def l1(a, b):
		return torch.mean(torch.abs(a - b), dim=-1)
	
	encoder.eval()
	predictor.eval()

	A = 4 # NOTE: this is hardcoded for deformable tasks
	N = conf.num_samples
	max_std = 1

	grads = []

	obs_0 = init_obs.repeat(N, 1, 1, 1, 1).to(device)
	state_0 = torch.zeros_like(init_state.repeat(N, 1, 1)).to(device)
	obs_g = goal_obs.to(device)

	z_0 = forward_target(obs_0)
	z_g = forward_target(obs_g)
	z_g = z_g.repeat(N, 1, 1)
	
	sigma = torch.full((H, A), max_std, device=device)  # diag std
	mu = torch.zeros(H, A, device=device)
	eps = torch.randn(N, H, A, device=device)
	actions = mu.unsqueeze(0) + sigma.unsqueeze(0) * eps # [N,H,A]

	_z = z_0.clone()
	_s = state_0.clone()

	z_final = None
	for i in range(H):
		_z, _s = step_predictor(_z, actions[:, i, :].unsqueeze(1), _s)
		z_final = _z  # Get final prediction

	# Compute MSE 
	value = -1 * l1(z_final.flatten(1).clone(), z_g.flatten(1).clone())  # Negative because we want to maximize negative loss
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
	
	print(f"ESNR calc time: {time.time() - start_time:.2f}s over {N} samples")

	# Logging
	snr_scalar = snrs.mean().item()
	var_scalar = grad_std.mean().item()
	mu_scalar = grad_mean.norm(p=2).item()
	return {
		"pi_snr": snr_scalar,
		"pi_var": var_scalar,
		"pi_mu": mu_scalar,
	}
