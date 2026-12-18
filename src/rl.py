from typing import Literal, Callable, Tuple
from src.models.stack_gru import StackAugmentedGRU
import torch
from tqdm import trange


def sample_trajectories(net: StackAugmentedGRU, n: int, device: str, decode: Callable[int, str]) -> Tuple[List[str], torch.Tensor]:
    trajs = net.sample(batch_size=n, device=device)
    str_list = []
    for tokens, mask in zip(trajs["tokens"], traj["mask"]):
        tokens = tokens[mask]
        str_list.append("".join([decode(ix) for ix in tokens]))
    return str_list, trajs["log_probs"].sum(dim=-1).exp()


def reinforce(
    policy_net: StackAugmentedGRU,
    credit_assignment: Literal["all", "last"],
    n_steps: int,
    traj_per_step: int,
    reward_fn: Callable
    ):
    # reward takes batch of strings and returns either single reward or tensor of shape (n_strings) with per-string reward
    optim = torch.optim.Adam(policy_net.parameters())
    policy_net.train()
    for step in (t:=trange(n_steps)):
        optim.zero_grad()
        molecules, probs = sample_trajectories(policy_net, traj_per_step)
        reward = reward_fn(molecules)
        objective = - (reward * probs).sum()
        objective.backward()
        t.set_description(f"reward={-objective}")
        optim.step()

