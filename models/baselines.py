import torch
from typing import List, Tuple


def get_greedy_allocation_with_radius(vehicle_locations, active_tasks, task_ids, obs_radius):
    """
    Assigns each vehicle to its closest active task based on Euclidean distance,
    strictly constrained by the agent's observation radius.
    
    Returns:
        fleet_allocations (Dict[int, List[Tuple[int, List[float]]]]): 
        Dictionary mapping agent_id to a list containing the single closest task tuple.
        Returns an empty list [] if no tasks are within the observation radius.
    """
    no_vehicles = vehicle_locations.size(0)
    fleet_allocations = {i: [] for i in range(no_vehicles)}
    
    # Edge case: If there are no active tasks, return empty allocations
    if active_tasks.size(0) == 0:
        return fleet_allocations

    # 1. Calculate pairwise distances
    # vehicle_locations shape: (V, 2), active_tasks shape: (T, 2)
    # distances shape: (V, T) - matrix of distances from every vehicle to every task
    distances = torch.cdist(vehicle_locations, active_tasks)

    # 2. Get BOTH the minimum distances and their corresponding indices
    # This prevents us from having to do a separate lookup for the distance value
    min_distances, closest_task_indices = torch.min(distances, dim=1)

    # 3. Format the output, applying the observation radius filter
    for agent_id in range(no_vehicles):
        min_dist = min_distances[agent_id].item()
        task_idx = closest_task_indices[agent_id].item()
        
        # Check if the closest task is actually within the physical line of sight
        if min_dist <= obs_radius:
            global_task_id = task_ids[task_idx]
            location = active_tasks[task_idx].tolist()
            
            # Wrap in a list to match the List[Tuple] format expected downstream
            fleet_allocations[agent_id] = [(global_task_id, location)]
        else:
            # The agent is blind. The queue remains empty, which will seamlessly 
            # trigger the random-walk exploration in your kinematics engine.
            fleet_allocations[agent_id] = []
            
    return fleet_allocations


def kmeans_pytorch(X: torch.Tensor, num_clusters: int, num_iterations: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    A lightweight, PyTorch-native K-Means clustering algorithm.
    """
    # Randomly initialize centroids from existing data points
    indices = torch.randperm(X.shape[0])[:num_clusters]
    centroids = X[indices]
    
    cluster_assignments = torch.zeros(X.shape[0], dtype=torch.long, device=X.device)
    
    for _ in range(num_iterations):
        # Calculate distance from all points to all centroids
        distances = torch.cdist(X, centroids)
        cluster_assignments = torch.argmin(distances, dim=1)
        
        # Update centroid positions to the mean of their assigned points
        new_centroids = []
        for k in range(num_clusters):
            cluster_points = X[cluster_assignments == k]
            if len(cluster_points) > 0:
                new_centroids.append(cluster_points.mean(dim=0))
            else:
                new_centroids.append(centroids[k]) # Keep previous centroid if cluster is empty
        centroids = torch.stack(new_centroids)
        
    return centroids, cluster_assignments



def get_all_nearest_allocation_with_radius(vehicle_locations, active_tasks, task_ids, obs_radius):
    """
    Finds every active task for each vehicle that falls within the observation radius.
    
    Returns:
        fleet_allocations (Dict[int, List[Tuple[int, List[float]]]]): 
        Dictionary mapping agent_id to a list of ALL visible task tuples.
    """
    no_vehicles = vehicle_locations.size(0)
    no_tasks = active_tasks.size(0)
    fleet_allocations = {i: [] for i in range(no_vehicles)}
    
    # Edge case: No active tasks remaining in the environment
    if no_tasks == 0:
        return fleet_allocations

    # 1. Calculate pairwise Euclidean distances (Vehicles x Tasks)
    # Shape: (no_vehicles, no_tasks)
    distances = torch.cdist(vehicle_locations, active_tasks)

    # 2. Iterate through each agent to filter tasks by radius
    for agent_id in range(no_vehicles):
        # Create a boolean mask for tasks within the observation radius (r_o)
        in_radius_mask = distances[agent_id] <= obs_radius
        
        # Extract the indices where the mask is True
        visible_indices = in_radius_mask.nonzero(as_tuple=True)[0]
        
        assigned_tasks = []
        for idx in visible_indices:
            task_idx = idx.item()
            global_task_id = task_ids[task_idx]
            location = active_tasks[task_idx].tolist()
            
            # Format as (global_id, [x, y]) for the OR-Tools micro-planner
            assigned_tasks.append((global_task_id, location))
            
        fleet_allocations[agent_id] = assigned_tasks
            
    return fleet_allocations



def get_decentralized_kmeans_allocation(
    agent_idx: int,
    vehicle_locations: torch.Tensor,
    active_tasks: torch.Tensor,
    task_ids: List[int],
    obs_radius: float = 0.5,
    comm_radius: float = 0.5
) -> List[Tuple[int, List[float]]]:
    """
    Groups locally visible tasks into K clusters and greedily assigns the ego agent to one.
    """
    ego_location = vehicle_locations[agent_idx].unsqueeze(0)
    
    # 1. Apply Partial Observability (Exact same logic as Task 2)
    city_distances = torch.norm(active_tasks - ego_location, dim=1)
    local_city_mask = city_distances <= obs_radius
    local_cities = active_tasks[local_city_mask]
    
    vehicle_distances = torch.norm(vehicle_locations - ego_location, dim=1)
    local_vehicle_mask = vehicle_distances <= comm_radius
    local_vehicles = vehicle_locations[local_vehicle_mask]
    
    # 2. Edge Cases: No tasks visible, or ego agent is entirely alone
    if len(local_cities) == 0:
        return []
        
    if len(local_vehicles) == 1:
        # Agent is alone: it claims all visible tasks
        ego_assigned_tasks = []
        active_task_mapping = torch.where(local_city_mask)[0]
        for i in range(len(local_cities)):
            global_idx = active_task_mapping[i].item()
            ego_assigned_tasks.append((task_ids[global_idx], local_cities[i].tolist()))
        return ego_assigned_tasks

    # 3. Cluster the visible environment
    # Number of clusters equals the number of vehicles communicating in this sector
    K = min(len(local_cities), len(local_vehicles))
    centroids, cluster_assignments = kmeans_pytorch(local_cities, K)
    
    # 4. Resolve Cluster Ownership
    # Calculate distance from all local vehicles to all computed centroids
    dist_v_c = torch.cdist(local_vehicles, centroids)
    
    # Determine the ego agent's index within the local subset
    ego_local_idx = local_vehicle_mask[:agent_idx].sum().item()
    
    assigned_centroids = {}
    unassigned_vehicles = list(range(len(local_vehicles)))
    unassigned_centroids = list(range(K))
    
    # Greedily match local vehicles to centroids to prevent overlap
    while unassigned_vehicles and unassigned_centroids:
        sub_dist = dist_v_c[unassigned_vehicles][:, unassigned_centroids]
        min_idx = torch.argmin(sub_dist).item()
        
        # Decode the flattened index back to row/col
        v_idx_local = min_idx // len(unassigned_centroids)
        c_idx_local = min_idx % len(unassigned_centroids)
        
        v = unassigned_vehicles[v_idx_local]
        c = unassigned_centroids[c_idx_local]
        assigned_centroids[v] = c
        
        unassigned_vehicles.remove(v)
        unassigned_centroids.remove(c)
        
    # 5. Extract Tasks and Map Back to Global IDs
    if ego_local_idx not in assigned_centroids:
        # Happens if there are more vehicles than tasks in the radius
        return []
        
    ego_centroid = assigned_centroids[ego_local_idx]
    ego_local_task_indices = torch.where(cluster_assignments == ego_centroid)[0]
    
    active_task_mapping = torch.where(local_city_mask)[0]
    ego_assigned_tasks = []
    
    for local_idx in ego_local_task_indices:
        active_task_idx = active_task_mapping[local_idx].item()
        global_task_id = task_ids[active_task_idx]
        location = active_tasks[active_task_idx].tolist()
        ego_assigned_tasks.append((global_task_id, location))
        
    return ego_assigned_tasks