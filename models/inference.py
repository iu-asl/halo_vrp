import torch

def get_decentralized_allocation(
    subgraph, 
    policy, 
    ego_agent_idx, 
    local_vehicle_mask, 
    local_city_mask, 
    active_tasks,
    task_ids  # <-- NEW: Pass in the global tracking list
):
    if subgraph['cities'].x.size(0) == 0:
        return []

    policy.eval()
    with torch.no_grad():
        probs, logits = policy(subgraph)
        
    actions, _ = policy.action_greedy(probs, logits)
    
    ego_local_idx = local_vehicle_mask[:ego_agent_idx].sum().item()
    actions_flat = actions.squeeze(0) 
    ego_local_task_indices = torch.where(actions_flat == ego_local_idx)[0]
    
    active_task_mapping = torch.where(local_city_mask)[0]
    ego_assigned_tasks = []
    
    for local_idx in ego_local_task_indices:
        active_task_idx = active_task_mapping[local_idx].item()
        
        # <-- THE FIX: Look up the permanent global ID -->
        global_task_id = task_ids[active_task_idx] 
        
        location = active_tasks[active_task_idx].tolist()
        
        # Append the global ID instead of the shifting tensor row
        ego_assigned_tasks.append((global_task_id, location))
        
    return ego_assigned_tasks