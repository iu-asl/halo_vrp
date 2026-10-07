from models.policy import Policy
import torch
from torch_geometric.data import HeteroData


def validate(data, batch_graph, policy, no_cities, no_vehicles):
    # get batch size of validation data
    batch_size = data.shape[0]
    
    # calculate probabilities and actions from policy
    v_probs, v_logits = policy(batch_graph)
    actions, _ = policy.action_greedy(v_probs, v_logits)

    # use heuristic solver to get cost
    length, imbalance = policy.get_cost(actions, data, no_cities, no_vehicles)
    cost = torch.tensor(length)

    return sum(cost) / batch_size

