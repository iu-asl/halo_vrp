import matplotlib.pyplot as plt
import numpy as numpy

import torch
from torch_geometric.data import HeteroData, Batch
from torch_geometric.nn import knn, radius


# TRAINING
def get_static_indices(batch_size, no_cities, no_vehicles, device):
    """
    Pre-calculates static index vectors and batch assignments that remain 
    constant throughout training.
    """
    # pre-calculating batch vectors 
    batch_vec_cities = torch.arange(batch_size, device=device).repeat_interleave(no_cities)
    batch_vec_vehicles = torch.arange(batch_size, device=device).repeat_interleave(no_vehicles)

    # pre-calculating connectivity vectors for fully connected target -> vehicle 
    city_range = torch.arange(no_cities, device=device)
    vehicle_range = torch.arange(no_vehicles, device=device)

    city_grid, vehicle_grid = torch.meshgrid(city_range, vehicle_range, indexing='ij')

    local_city = city_grid.flatten()
    local_vehicle = vehicle_grid.flatten()

    batch_ids = torch.arange(batch_size, device=device)

    city_offsets = (batch_ids * no_cities).view(-1,1)
    vehicle_offsets = (batch_ids * no_vehicles).view(-1,1)

    city_seenby_idx = (city_offsets + local_city).flatten()
    vehicle_sees_idx = (vehicle_offsets + local_vehicle).flatten()

    return {
            "batch_vec_cities": batch_vec_cities,
            "batch_vec_vehicles": batch_vec_vehicles,
            "city_seenby_idx": city_seenby_idx,
            "vehicle_sees_idx": vehicle_sees_idx
        }


def build_batch_graph(data, static_indices, no_cities, no_vehicles, k_neighbors):
    cities_batch = data[:, :no_cities, :]
    vehicles_batch = data[:, no_cities:, :]

    voronoi_counts = calculate_voronoi_counts(cities_batch, vehicles_batch)
    voronoi_counts = voronoi_counts / no_cities

    cities_flat = cities_batch.reshape(-1, 2)
    vehicles_flat = vehicles_batch.reshape(-1, 2)
    density_flat = voronoi_counts.reshape(-1, 1)

    batch_graph = HeteroData()

    batch_graph['cities'].x = cities_flat
        
    batch_graph['vehicles'].x = torch.cat([vehicles_flat, density_flat], dim=1)

    # add batch assignment to PyG graph
    batch_graph['cities'].batch = static_indices['batch_vec_cities']
    batch_graph['vehicles'].batch = static_indices['batch_vec_vehicles']

    # create edges between cities <-> cities and vehicles <-> vehicles using knn
    # knn(x, y, ...): for each element in y, finds neighbors in x
    city_neighbor_idx, city_center_idx = knn(
        x=cities_flat,
        y=cities_flat,
        k=k_neighbors,
        batch_x=static_indices['batch_vec_cities'],
        batch_y=static_indices['batch_vec_cities']
    )

    batch_graph['cities', 'near', 'cities'].edge_index = torch.stack(
        [city_neighbor_idx, city_center_idx], dim=0
    )

    vehicle_neighbor_idx, vehicle_center_idx = knn(
        x=vehicles_flat,
        y=vehicles_flat,
        # k=torch.randint(0, k_neighbors, ()),
        k=2,
        # r=0.5,
        batch_x=static_indices['batch_vec_vehicles'],
        batch_y=static_indices['batch_vec_vehicles']
    )

    batch_graph['vehicles', 'clustered_with', 'vehicles'].edge_index = torch.stack(
        [vehicle_neighbor_idx, vehicle_center_idx], dim=0
    )
    
    # create edges in which each city is connected to its closest vehicles.
    assign_idx_city, neighbor_idx_vehicle = knn(
        x=vehicles_flat, 
        y=cities_flat,    
        k=5,              
        batch_x=static_indices['batch_vec_vehicles'],
        batch_y=static_indices['batch_vec_cities']
    )
    # Already in [City, Vehicle] format
    batch_graph['cities', 'seen_by', 'vehicles'].edge_index = torch.stack(
        [assign_idx_city, neighbor_idx_vehicle], dim=0
    )

    return batch_graph


# EXECUTION
def create_localized_subgraph(
    ego_agent_idx, 
    vehicle_locations, 
    active_tasks, 
    obs_radius=0.3, 
    comm_radius=0.2, 
    k_neighbors=5
):
    """
    Constructs a localized HeteroData graph for a single ego agent using absolute coordinates.
    """
    # 1. Isolate the Ego Agent
    ego_location = vehicle_locations[ego_agent_idx].unsqueeze(0)  # Shape: (1, 2)
    
    # 2. Filter Local Cities (Tasks within observation radius)
    city_distances = torch.norm(active_tasks - ego_location, dim=1)
    local_city_mask = city_distances <= obs_radius
    local_cities = active_tasks[local_city_mask]
    
    # 3. Filter Local Vehicles (Fleet within communication radius)
    vehicle_distances = torch.norm(vehicle_locations - ego_location, dim=1)
    local_vehicle_mask = vehicle_distances <= comm_radius
    local_vehicles = vehicle_locations[local_vehicle_mask]
    
    # 4. Calculate Density Feature (Voronoi Counts)
    no_local_cities = local_cities.size(0)
    no_local_vehicles = local_vehicles.size(0)
    
    if no_local_cities > 0 and no_local_vehicles > 0:
        # Assuming calculate_voronoi_counts expects a batch dimension [B, N, 2]
        voronoi_counts = calculate_voronoi_counts(
            local_cities.unsqueeze(0), 
            local_vehicles.unsqueeze(0)
        ).squeeze(0)  # Remove batch dim after calculation
        density = (voronoi_counts / no_local_cities).view(-1, 1)
    else:
        # Fallback if no tasks are visible
        density = torch.zeros((no_local_vehicles, 1), device=vehicle_locations.device)

    # 5. Initialize Subgraph
    subgraph = HeteroData()
    subgraph['cities'].x = local_cities
    subgraph['vehicles'].x = torch.cat([local_vehicles, density], dim=1)

    # Create batch vectors of all zeros for the single instance
    subgraph['cities'].batch = torch.zeros(no_local_cities, dtype=torch.long, device=local_cities.device)
    subgraph['vehicles'].batch = torch.zeros(no_local_vehicles, dtype=torch.long, device=local_vehicles.device) 
    
    # 6. Edges: Cities <-> Cities
    # Use min() to prevent KNN from crashing if fewer nodes exist than the requested K
    k_cities = min(k_neighbors, no_local_cities)
    if k_cities > 0:
        # PyG knn without batch arguments defaults to a single graph
        city_neighbor_idx, city_center_idx = knn(x=local_cities, y=local_cities, k=k_cities)
        subgraph['cities', 'near', 'cities'].edge_index = torch.stack(
            [city_neighbor_idx, city_center_idx], dim=0
        )
    else:
        subgraph['cities', 'near', 'cities'].edge_index = torch.empty((2, 0), dtype=torch.long)

    # 7. Edges: Vehicles <-> Vehicles
    k_vehicles = min(2, no_local_vehicles)
    if k_vehicles > 0:
        vehicle_neighbor_idx, vehicle_center_idx = knn(x=local_vehicles, y=local_vehicles, k=k_vehicles)
        subgraph['vehicles', 'clustered_with', 'vehicles'].edge_index = torch.stack(
            [vehicle_neighbor_idx, vehicle_center_idx], dim=0
        )
    else:
        subgraph['vehicles', 'clustered_with', 'vehicles'].edge_index = torch.empty((2, 0), dtype=torch.long)

    # 8. Edges: Cities <-> Vehicles
    k_seen = min(5, no_local_vehicles)
    if k_seen > 0 and no_local_cities > 0:
        assign_idx_city, neighbor_idx_vehicle = knn(x=local_vehicles, y=local_cities, k=k_seen)
        subgraph['cities', 'seen_by', 'vehicles'].edge_index = torch.stack(
            [assign_idx_city, neighbor_idx_vehicle], dim=0
        )
    else:
        subgraph['cities', 'seen_by', 'vehicles'].edge_index = torch.empty((2, 0), dtype=torch.long)

    return subgraph, local_city_mask, local_vehicle_mask


def find_local_tasks(
    ego_agent_idx, 
    vehicle_locations, 
    active_tasks, 
    obs_radius=0.3, 
    comm_radius=0.2, # Kept to prevent TypeError in your main loop
    k_neighbors=5    # Kept to prevent TypeError in your main loop
):
    """
    Stripped-down spatial filter. 
    Bypasses graph construction and returns a list of nearby tasks formatted for OR-Tools.
    """
    # 1. Isolate the Ego Agent's 2D coordinates (Shape: (2,))
    ego_location = vehicle_locations[ego_agent_idx]
    
    # 2. Calculate Euclidean distances to all active tasks
    city_distances = torch.norm(active_tasks - ego_location, dim=1)
    
    # 3. Find indices of tasks strictly within the observation radius
    within_radius_indices = (city_distances <= obs_radius).nonzero(as_tuple=True)[0]
    
    # 4. Format the output to exactly what open_ortools_planner expects: [(index, [x, y]), ...]
    nearby_tasks = []
    for idx in within_radius_indices:
        env_index = idx.item()
        nearby_tasks.append((env_index, active_tasks[env_index].tolist()))
        
    return nearby_tasks


# MISC
def calculate_voronoi_counts(cities, vehicles):
    """
    Computes Voronoi counts dynamically for either 3D (batched) or 2D (unbatched) inputs.
    """
    # Check if we are in batched training mode (3D) or unbatched simulation mode (2D)
    is_batched = cities.dim() == 3
    
    # 1. Compute Pairwise Distance Matrix
    # torch.cdist natively handles both 2D and 3D inputs without modification
    dists = torch.cdist(cities, vehicles)
    
    # 2. Find the "Winner" for each city
    if is_batched:
        nearest_vehicle_idx = torch.argmin(dists, dim=2)
        num_classes = vehicles.shape[1]
    else:
        nearest_vehicle_idx = torch.argmin(dists, dim=1)
        num_classes = vehicles.shape[0]
        
    # 3. Count the wins
    votes = torch.nn.functional.one_hot(nearest_vehicle_idx, num_classes=num_classes)
    
    # 4. Sum over the cities to get total count per vehicle
    if is_batched:
        counts = votes.sum(dim=1).float()
        return counts.unsqueeze(2)  # Returns [Batch_Size, Num_Vehicles, 1]
    else:
        counts = votes.sum(dim=0).float()
        return counts.unsqueeze(1)  # Returns [Num_Vehicles, 1]