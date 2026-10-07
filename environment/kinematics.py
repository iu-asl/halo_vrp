import math
import torch

def step_vehicles(vehicle_locations, active_tasks, task_ids, agent_routes, step_distance):
    """
    Moves vehicles along their routes by step_distance. Handles overshooting targets 
    and seamlessly continuing to the next.
    """
    # Clone to avoid in-place modification issues during calculations
    new_locations = vehicle_locations.clone()
    completed_global_ids = []

    for agent_id, route in agent_routes.items():
        budget = step_distance
        current_loc = new_locations[agent_id]
        
        # 1. Skip if agent has no tasks
        if not route:
            # Generate a random angle between 0 and 2*pi
            theta = torch.rand(1).item() * 2 * math.pi
            
            # Create a unit direction vector
            direction = torch.tensor([math.cos(theta), math.sin(theta)], device=current_loc.device)
            
            # Move the agent and clamp coordinates to the [0, 1] unit square
            proposed_loc = current_loc + (direction * step_distance)
            new_locations[agent_id] = torch.clamp(proposed_loc, min=0.0, max=1.0)
            continue
            
        route_queue = route.copy()

        # 2. Consume travel budget
        while budget > 0 and len(route_queue) > 0:
            global_target_id = route_queue[0]
            
            # Map the global ID back to the current active_tasks tensor index
            try:
                current_tensor_idx = task_ids.index(global_target_id)
            except ValueError:
                # Failsafe: Task was somehow already completed by another agent
                route_queue.pop(0)
                continue
                
            target_loc = active_tasks[current_tensor_idx]
            
            # Calculate Euclidean distance and direction
            dist = torch.norm(target_loc - current_loc).item()
            
            if dist <= budget:
                # OVERSHOOT: Agent reaches the target with budget to spare
                current_loc = target_loc
                budget -= dist
                route_queue.pop(0)
                
                # Log completion (ensure no duplicates if multiple agents hit it)
                if global_target_id not in completed_global_ids:
                    completed_global_ids.append(global_target_id)
            else:
                # STANDARD STEP: Agent moves toward target and exhausts budget
                direction_vector = (target_loc - current_loc) / dist
                current_loc = current_loc + (direction_vector * budget)
                budget = 0 
                
        # 3. Update the agent's actual location in the tensor
        new_locations[agent_id] = current_loc
        
    return new_locations, completed_global_ids


