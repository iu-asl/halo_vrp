import torch
from typing import Tuple, List

def initialize_state(
    testing_data: torch.Tensor, 
    no_cities: int
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """
    Parses the raw VRP testing data into separate, mutable tensors for vehicles and tasks.
    
    This function expects a 2D tensor where the first `no_cities` rows represent task 
    coordinates, and the remaining rows represent centered vehicle coordinates. 
    Using `.clone()` ensures that dynamic updates during the simulation tick do not 
    mutate the original testing dataset.

    Args:
        testing_data (torch.Tensor): A 2D tensor of shape (no_cities + no_vehicles, 2) 
                                     containing the initial [x, y] coordinates.
        no_cities (int): The number of tasks (cities) in the instance, used to slice the tensor.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, List[int]]:
            - vehicle_locations: Tensor of shape (no_vehicles, 2).
            - active_tasks: Tensor of shape (no_cities, 2).
            - task_ids: List of global task IDs [0, 1, ..., no_cities - 1].
    """
    # Slice the top portion for cities/tasks
    active_tasks = testing_data[:no_cities, :].clone()
    
    # Slice the bottom portion for vehicles
    vehicle_locations = testing_data[no_cities:, :].clone()
    
    # Initialize tracking IDs sequentially
    task_ids = list(range(no_cities))
    
    return vehicle_locations, active_tasks, task_ids


def prune_completed_tasks(
    active_tasks: torch.Tensor, 
    task_ids: List[int], 
    completed_ids: List[int],
    task_id_to_coords: dict
) -> Tuple[torch.Tensor, List[int]]:
    """
    Filters out completed tasks from the active environment state.
    
    This function uses boolean masking to efficiently drop rows from the active_tasks 
    tensor. Keeping the tensor sizes as small as possible ensures that the subsequent 
    k-nearest neighbors (k-NN) edge calculations for the HeteroData graph remain fast.

    Args:
        active_tasks (torch.Tensor): Current unvisited task coordinates, shape (N, 2).
        task_ids (List[int]): Global IDs corresponding to the rows in active_tasks.
        completed_ids (List[int]): Global IDs of the tasks completed in the current tick.

    Returns:
        Tuple[torch.Tensor, List[int]]:
            - Updated active_tasks tensor with completed tasks removed.
            - Updated task_ids list.
    """
    if not completed_ids:
        return active_tasks, task_ids, task_id_to_coords

    completed_set = set(completed_ids)

    # Pop completed ids from dictionary
    for id in completed_ids:
        task_id_to_coords.pop(id, None)

    # Create a boolean list: True if the task is STILL active, False if completed
    keep_mask = [t_id not in completed_set for t_id in task_ids]
    
    # Convert to a PyTorch boolean tensor, ensuring it remains on the same device (CPU/GPU)
    tensor_mask = torch.tensor(keep_mask, dtype=torch.bool, device=active_tasks.device)
    
    # Filter the tensor and the ID list
    updated_active_tasks = active_tasks[tensor_mask]
    updated_task_ids = [t_id for t_id, keep in zip(task_ids, keep_mask) if keep]
    
    return updated_active_tasks, updated_task_ids, task_id_to_coords

if __name__ == '__main__':
    no_cities = 100
    no_vehicles = 10

    data = torch.concat([
                torch.rand(size=[no_cities, 2]), 
                (torch.rand(size=[no_vehicles, 2]) * 0.02) + 0.49
                ], dim=0)
    
    vehicle_locations, active_tasks, task_ids = initialize_state(data, no_cities)
    
    print(f'Vehicle locations: {vehicle_locations.shape}')
    print(f'Active tasks: {active_tasks.shape}')
    print(f'Task IDs: {task_ids}')