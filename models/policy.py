import torch
import torch.nn as nn
from torch.distributions import Categorical
import multiprocessing as mp
from statistics import stdev

from models.network import HeteroCityVehicleNet
from routing.ortools_tsp import solve


def solve_single_instance(args):
    """
    Helper function to solve a single VRP instance.
    This runs on a separate CPU core.
    """
    # Unpack arguments
    action_row, data_row, no_cities, no_vehicles = args
    
    # Reconstruct the tours based on the action
    # Note: data_row is already scaled by 1000 and converted to list in the main thread
    sub_tours = [[] for _ in range(no_vehicles)]
    
    # 1. Add Depots to every vehicle's tour
    for j in range(no_vehicles):
        depot = data_row[no_cities + j] # Shape: [x, y]
        sub_tours[j].append(depot)
        
    # 2. Add Cities to the assigned vehicle's tour
    # action_row contains vehicle indices for each city
    # data_row[:no_cities] contains city coordinates
    for city_idx, vehicle_id in enumerate(action_row):
        city_coord = data_row[city_idx]
        sub_tours[vehicle_id].append(city_coord)

    # 3. Solve TSP for each subtour
    tour_lengths = []
    tour_counts = []
    
    for vehicle_id in range(no_vehicles):
        instance = sub_tours[vehicle_id]
        
        # Calculate length using OR-Tools
        # Note: solve() usually expects int inputs if it uses OR-Tools routing model directly, 
        # but your previous code handled floats by scaling. 
        # We assume data_row is already scaled.
        sub_tour_length, _ = solve(instance)
        
        # Scale back down for the reward calculation
        tour_lengths.append(sub_tour_length / 1000.0)
        tour_counts.append(len(instance))

    # 4. Compute Metrics
    max_length = max(tour_lengths)
    imbalance = stdev(tour_counts) if len(tour_counts) > 1 else 0.0
    
    return max_length, imbalance


class Policy(nn.Module):
    def __init__(self, metadata, hidden_dim, out_dim):
        super().__init__()
        self.gnn = HeteroCityVehicleNet(metadata, hidden_dim, out_dim)
        self.num_workers = 8
        
    def forward(self, batch_graph):
        x_dict = batch_graph.x_dict
        edge_index_dict = batch_graph.edge_index_dict

        batch_dict = {
            'cities': batch_graph['cities'].batch,
            'vehicles': batch_graph['vehicles'].batch
        }

        probs, logits = self.gnn(x_dict, edge_index_dict, batch_dict)

        return probs, logits
    

    def action_sample(self, probs, logits):
        """
        Samples actions based on probabilities.

        Returns:
        action: A [1 x no_cities] vector where each element is the vehicle ID assigned to the target.
        log_prob: The log probabilities of the sampled actions.
        """
        # dist = Categorical(probs.transpose(2,1)) # create distribution from probabilities
        dist = Categorical(logits=logits.transpose(2,1))

        action = dist.sample() # sample actions from distribution
        log_prob = dist.log_prob(action) # calculate log_probabilities

        return action, log_prob
    

    def action_greedy(self, probs, logits):
        """
        Takes argmax of logits for greedy action.

        Returns:
        action: A [1 x no_cities] vector where each element is the vehicle ID assigned to the target.
        """
        return logits.transpose(2,1).argmax(dim=2), None
    

    def get_cost(self, action, data, no_cities, no_vehicles):
        """
        Parallelized get_cost calculation.
        """
        batch_size = data.shape[0]
        
        # 1. Prepare Data for Multiprocessing
        # We must move tensors to CPU and convert to lists BEFORE spawning processes.
        # This prevents CUDA initialization errors in worker processes.
        
        # Scale data once here (vectorized) instead of inside the loop
        data_scaled = (data * 1000).cpu().tolist()
        action_list = action.cpu().tolist()
        
        # Create a list of arguments for each batch element
        # Each element is a tuple: (action_row, data_row, no_cities, no_vehicles)
        map_args = []
        for i in range(batch_size):
            map_args.append((action_list[i], data_scaled[i], no_cities, no_vehicles))

        # 2. Run Parallel Solving
        # We use a Pool context manager to ensure processes are cleaned up
        with mp.Pool(processes=self.num_workers) as pool:
            results = pool.map(solve_single_instance, map_args)
            
        # 3. Unpack Results
        # results is a list of tuples: [(max_len_0, imb_0), (max_len_1, imb_1), ...]
        subtour_max_lengths = [r[0] for r in results]
        subtour_imbalances = [r[1] for r in results]

        return subtour_max_lengths, subtour_imbalances
    
    
    def get_cost_detailed(self, action, data, no_cities, no_vehicles):
        subtour_max_lengths = [0 for _ in range(data.shape[0])] # data.shape[0] == batch_size
        subtour_imbalances = [0 for _ in range(data.shape[0])]
        
        data = data * 1000 
        
        batch_complete_routes = [[[] for _ in range(no_vehicles)] for _ in range(data.shape[0])]
        sub_tours = [[[] for _ in range(no_vehicles)] for _ in range(data.shape[0])]
        for i in range(data.shape[0]):
            for j, tour in enumerate(sub_tours[i]):
                depot_idx = no_cities + j
                depot = data[i, depot_idx, :]

                tour.append((depot_idx, depot))
            for city_idx, (n, m) in enumerate(zip(action.tolist()[i], data.tolist()[i][:no_cities])): # data.tolist()[i][1:]):
                sub_tours[i][n].append((city_idx, m))
        
        for k in range(data.shape[0]):
            tour_imbalance = []
            for a in range(no_vehicles):
                instance = sub_tours[k][a]
                indices, coords = zip(*instance)
                
                sub_tour_length, relative_order = solve([*coords])
                sub_tour_length = sub_tour_length / 1000

                ordered_global_indices = [indices[idx] for idx in relative_order]
                batch_complete_routes[k][a] = ordered_global_indices
                
                if sub_tour_length >= subtour_max_lengths[k]:
                    subtour_max_lengths[k] = sub_tour_length

                tour_imbalance.append(len(instance))    
            subtour_imbalances[k] = stdev(tour_imbalance)
        return subtour_max_lengths, subtour_imbalances, batch_complete_routes