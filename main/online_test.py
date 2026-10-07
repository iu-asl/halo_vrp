import os
import pandas as pd
import time
import torch
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

# Environment imports
from environment.state_manager import initialize_state, prune_completed_tasks
from environment.kinematics import step_vehicles

# Model / Baseline imports
from graphs.build_graph import create_localized_subgraph
from models.inference import get_decentralized_allocation
from models.policy import Policy
from models.baselines import get_all_nearest_allocation_with_radius

# Routing / Utils
from routing.ortools_planner import open_ortools_planner
from utils.visualizer import VRPVisualizer


def simulate_online_vrp(
    testing_data: torch.Tensor,
    no_cities: int,
    no_vehicles: int,
    step_distance: float,
    plot: bool,
    obs_radius: float,
    comm_radius: float,
    hidden_percentage: float,
    method: str,
    policy: torch.nn.Module = None,
) -> Tuple[float, float]:
    """
    Unified orchestration loop for the Online VRP simulation pipeline.
    """
    total_steps = 0
    
    # 1. Setup & Initialization
    vehicle_locations, all_tasks, all_ids = initialize_state(testing_data, no_cities)
    
    num_hidden = int(no_cities * hidden_percentage)
    split_idx = no_cities - num_hidden

    active_tasks = all_tasks[:split_idx]
    task_ids = all_ids[:split_idx]

    hidden_pool_tasks = all_tasks[split_idx:]
    hidden_pool_ids = all_ids[split_idx:]

    task_id_to_coords = {tid: active_tasks[i].tolist() for i, tid in enumerate(task_ids)}
    
    if plot:
        visualizer = VRPVisualizer(no_vehicles)
        plt.ion()
    
    # 2. Main Simulation Loop
    while len(active_tasks) > 0:
        agent_routes = {}
        if method == "GNN":
            for agent_id in range(no_vehicles):
                subgraph, local_city_mask, local_vehicle_mask = create_localized_subgraph(
                    agent_id, vehicle_locations, active_tasks, obs_radius, comm_radius
                )
                assigned_tasks = get_decentralized_allocation(
                    subgraph, policy, agent_id, local_vehicle_mask, local_city_mask, active_tasks, task_ids
                )
                agent_routes[agent_id] = open_ortools_planner(vehicle_locations[agent_id].tolist(), assigned_tasks)

        if plot:
            visualizer.plot_frame(vehicle_locations, active_tasks, agent_routes, task_id_to_coords, total_steps)
        
        # Move vehicles
        vehicle_locations, completed_ids = step_vehicles(
            vehicle_locations=vehicle_locations, 
            active_tasks=active_tasks, 
            task_ids=task_ids, 
            agent_routes=agent_routes, 
            step_distance=step_distance
        )

        # Prune and Spawn Tasks
        if completed_ids:
            active_tasks, task_ids, task_id_to_coords = prune_completed_tasks(
                active_tasks=active_tasks, 
                task_ids=task_ids, 
                completed_ids=completed_ids,
                task_id_to_coords=task_id_to_coords
            )

            for _ in range(len(completed_ids)):
                if len(hidden_pool_tasks) > 0:
                    new_task = hidden_pool_tasks[0].unsqueeze(0)
                    new_id = hidden_pool_ids[0]
                    
                    active_tasks = torch.cat([active_tasks, new_task], dim=0)
                    task_ids.append(new_id)
                    task_id_to_coords[new_id] = new_task[0].tolist()
                    
                    hidden_pool_tasks = hidden_pool_tasks[1:]
                    hidden_pool_ids = hidden_pool_ids[1:]

        total_steps += 1
        if total_steps > 100:  # Step limit updated to 100
            break
        
    # 3. Finalization & Metrics
    final_makespan = total_steps * step_distance

    if plot:
        plt.ioff()
        plt.show()
    
    return final_makespan

def GNN_test(testing_data_batch, results, metadata, no_cities, no_vehicles, batch_size, device, model_path, hidden_percentage):
    """Wrapper to execute the GNN policy over the dataset batch."""
    # Initialize and load model
    policy = Policy(metadata=metadata, hidden_dim=64, out_dim=64).to(device)
    policy.load_state_dict(torch.load(model_path, map_location=device))
    policy.eval()

    obs_radius = 0.3
    comm_radius = 0.05

    for i in range(batch_size):
        makespan = simulate_online_vrp(
            testing_data=testing_data_batch[i], 
            no_cities=no_cities, 
            no_vehicles=no_vehicles, 
            step_distance=0.1, 
            plot=False,
            obs_radius=obs_radius,
            comm_radius=comm_radius,
            hidden_percentage=hidden_percentage,
            method="GNN",
            policy=policy
        )
        print(f'[GNN] Episode {i}: makespan {makespan:.4f}')
        results.append({
            'method': 'GNN',
            'num_cities': no_cities,
            'num_vehicles': no_vehicles,
            'hidden_percentage': hidden_percentage,
            'episode': i,
            'makespan': makespan,
        })
    return results


if __name__ == "__main__":
    device = 'cpu'
    seed = 13
    torch.manual_seed(seed)

    # Configuration Variable: "GNN"
    TEST_METHOD = "GNN"
    
    # Model path
    GNN_MODEL_PATH = f'./trained_networks/GNN_100T_10R_64HD.pth'
    
    batch_size = 500
    
    # Define test configurations: [no_cities, no_vehicles, hidden_percentage]
    test_cases = [
        [100, 10, 0.5],
        [100, 10, 0.0],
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
        no_cities, no_vehicles, hidden_pct = case
        print(f"\n{'='*50}")
        print(f"Testing Configuration: Cities={no_cities}, Vehicles={no_vehicles}, Hidden={hidden_pct*100}%")
        print(f"{'='*50}")

        # Load the dataset once for both algorithms
        data_path = f'./data/testing_data/test_{no_cities}_{no_vehicles}_{batch_size}'
        
        try:
            testing_data = torch.load(data_path, map_location=device)
        except FileNotFoundError:
            print(f"Dataset not found at {data_path}. Skipping this configuration.")
            continue

        results = []

        print("\nExecuting GNN...")
        results = GNN_test(
            testing_data_batch=testing_data, 
            results=results, 
            metadata=metadata, 
            no_cities=no_cities, 
            no_vehicles=no_vehicles, 
            batch_size=batch_size, 
            device=device, 
            model_path=GNN_MODEL_PATH,
            hidden_percentage=hidden_pct
        )


        # Save results for this specific configuration
        if results:
            df = pd.DataFrame(results)
            csv_name = f'test_results/results_{TEST_METHOD}_{no_cities}_{no_vehicles}_h{hidden_pct}.csv'
            df.to_csv(csv_name, index=False)
            print(f"\nSaved configuration results to {csv_name}")

    print("\nAll requested testing complete.")