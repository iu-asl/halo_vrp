import argparse
import os
import time
import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data, Batch

from graphs.build_graph import build_batch_graph, get_static_indices
from models.policy import Policy
from routing.ortools_vrp import solve_vrp
from utils.visualizer import plot_routes

import wandb


def GNN_test(testing_data, results, metadata, no_cities, no_vehicles, args):
    static_indices = get_static_indices(1, no_cities, no_vehicles, args.device)
    k_neighbors = 5

    # Initialize and load model
    policy = Policy(metadata=metadata, hidden_dim=64, out_dim=64).to(args.device)
    policy.load_state_dict(torch.load(args.model_path, map_location=torch.device(args.device)))
    policy.eval()

    costs, run_times = [], []
    for i in range(args.batch_size):
        data = testing_data[i].view(1, -1, 2)
        current_time = time.time_ns()

        batch_graph = build_batch_graph(data, static_indices, no_cities, no_vehicles, k_neighbors)
        
        # Forward pass
        probs, logits = policy(batch_graph)
        actions, log_probs = policy.action_greedy(probs, logits)

        run_time = time.time_ns() - current_time

        # Get reward
        length, imbalance, routes = policy.get_cost_detailed(actions, data, no_cities, no_vehicles)

        if args.plot:
            plot_routes(testing_data[i], routes[0], title=f"Solution Instance {i} (Cost: {length})")

        costs.append(length)
        run_times.append(run_time)

        entry = {
            'method': 'GNN',
            'trial': i,
            'time_limit': None, # N/A for GNN
            'run_time_sec': run_time / 1e9,
            'cost': length
        }
        results.append(entry)
        # print(f'[GNN] Instance {i} had cost of {length:.4f}')

    print(f'>>> GNN Mean makespan for {no_cities} cities is {np.array(costs).mean():.4f} (Avg time: {np.array(run_times).mean() / 1e9:.4f}s)')
    return results


def ORTools_test(testing_data, results, no_cities, no_vehicles, time_limits, args):
    for time_limit in time_limits:
        print(f'\n--- Running OR-Tools with {time_limit}s limit ---')
        costs = []
        for i in range(args.batch_size):
            data = testing_data[i]
            data[-no_vehicles:,:] = 0.5 # centering depot for OR Tools
            
            # Ensure data is on CPU for OR-Tools distance matrix calculation
            dist_matrix = torch.cdist(data.cpu(), data.cpu(), p=2) 
            max_route_distance, routes, _ = solve_vrp(dist_matrix, no_cities, no_vehicles, time_limit=time_limit)
            
            if args.plot:
                plot_routes(testing_data[i], routes, title=f"Solution Instance {i} (Cost: {max_route_distance})")

            costs.append(max_route_distance)

            entry = {
                'method': f'OR_Tools_{time_limit}s',
                'trial': i,
                'time_limit': time_limit,
                'run_time_sec': time_limit, # OR-Tools uses the budget
                'cost': max_route_distance
            }
            results.append(entry)
            print(f'[OR-Tools] Instance {i} had cost of {max_route_distance:.4f}')

        print(f'>>> OR-Tools Mean makespan with {time_limit}s budget is {np.array(costs).mean():.4f}')
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test GNN and OR-Tools routing models")
    
    # Configuration arguments
    parser.add_argument('--method', type=str, default='GNN', choices=['GNN', 'OR', 'BOTH'], 
                        help='Which method to test (GNN, OR, BOTH)')
    parser.add_argument('--model_path', type=str, default='./trained_networks/GNN_100T_10R_64HD.pth', 
                        help='Path to the trained GNN model')
    parser.add_argument('--batch_size', type=int, default=500, help='Batch size for testing')
    parser.add_argument('--device', type=str, default='cpu', help='Compute device (cpu or cuda)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--plot', type=bool, default=False, help='Visualize each solution')

    # Parse and set incoming arguments
    args = parser.parse_args()

    device = args.device
    seed = args.seed
    torch.manual_seed(seed)
    
    TEST_METHOD = args.method
    GNN_MODEL_PATH = args.model_path
    batch_size = args.batch_size
    
    # Define test cases: [no_cities, no_vehicles, time_limits_for_OR]
    test_cases = [
        [50, 10, [1, 2]],
        # [100, 10, [1, 2]],
    ]

    metadata = (
        ['cities', 'vehicles'],
        [
            ('cities', 'near', 'cities'), 
            ('vehicles', 'clustered_with', 'vehicles'), 
            ('cities', 'seen_by', 'vehicles'),
        ]
    )

    os.makedirs('test_results', exist_ok=True)

    for case in test_cases:
        no_cities, no_vehicles, time_limits = case
        print(f"\n{'='*50}")
        print(f"Testing Configuration: Cities={no_cities}, Vehicles={no_vehicles}")
        print(f"{'='*50}")

        # 3. Load the dataset once for both algorithms
        data_path = f'./data/testing_data/test_{no_cities}_{no_vehicles}_{batch_size}'
        try:
            testing_data = torch.load(data_path).to(device)
        except FileNotFoundError:
            print(f"Dataset not found at {data_path}. Skipping this configuration.")
            continue

        # Save separate files for each configuration
        results = []

        if TEST_METHOD in ["GNN", "BOTH"]:
            print("\nExecuting GNN...")
            results = GNN_test(testing_data, results, metadata, no_cities, no_vehicles, args)
        
        if TEST_METHOD in ["OR", "BOTH"]:
            print("\nExecuting OR-Tools...")
            results = ORTools_test(testing_data, results, no_cities, no_vehicles, time_limits, args)

        # Save results for this specific city/vehicle configuration
        if results:
            df = pd.DataFrame(results)
            csv_name = f'test_results/results_{TEST_METHOD}_{no_cities}_{no_vehicles}.csv'
            df.to_csv(csv_name, index=False)
            print(f"\nSaved configuration results to {csv_name}")

    print("\nAll requested testing complete.")