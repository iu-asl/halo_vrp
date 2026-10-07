import math
from google.protobuf.duration_pb2 import Duration
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

def open_ortools_planner(agent_location, ego_assigned_tasks):
    """
    Takes the agent's current location and its assigned tasks, 
    and returns an ordered list of active_task indices to visit.
    """
    # 1. Edge Case: No tasks assigned or only 1 task assigned
    if not ego_assigned_tasks:
        return []
    if len(ego_assigned_tasks) == 1:
        return [ego_assigned_tasks[0][0]]

    # 2. Build the locations list
    # Node 0 is the agent's current location
    locations = [agent_location] + [task[1] for task in ego_assigned_tasks]

    # 3. Create Distance Matrix with "Free Return" Trick
    distance_matrix = {}
    for from_node in range(len(locations)):
        distance_matrix[from_node] = {}
        for to_node in range(len(locations)):
            if from_node == to_node:
                distance_matrix[from_node][to_node] = 0
            elif to_node == 0:  
                # MAGIC TRICK: Returning to the start costs 0, creating an Open-Ended TSP
                distance_matrix[from_node][to_node] = 0
            else:
                # Standard Euclidean distance (scaled for OR-Tools integers)
                dx = locations[from_node][0] - locations[to_node][0]
                dy = locations[from_node][1] - locations[to_node][1]
                distance_matrix[from_node][to_node] = int(math.hypot(dx, dy) * 1000)

    # 4. Standard OR-Tools Setup
    manager = pywrapcp.RoutingIndexManager(len(locations), 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return distance_matrix[from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        # routing_enums_pb2.FirstSolutionStrategy.CHRISTOFIDES
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )

    # search_parameters.local_search_metaheuristic = (
    #     routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    # )
    
    duration = Duration()
    duration.FromMilliseconds(5)
    search_parameters.time_limit.CopyFrom(duration)

    # 5. Solve
    solution = routing.SolveWithParameters(search_parameters)

    if not solution:
        # Fallback to the original unordered list if solver fails
        return [task[0] for task in ego_assigned_tasks]

    # 6. Parse and Map Output
    plan_output = []
    index = routing.Start(0)
    while not routing.IsEnd(index):
        plan_output.append(manager.IndexToNode(index))
        index = solution.Value(routing.NextVar(index))
        
    # plan_output looks like [0, 3, 1, 2]. (OR-Tools handles the final 0 via IsEnd)
    # We strip the first element (Node 0, the current location)
    route_nodes = plan_output[1:]
    
    # Map the local OR-Tools indices back to the active_task indices
    # Node 1 in OR-Tools is ego_assigned_tasks[0]
    final_route = [ego_assigned_tasks[i - 1][0] for i in route_nodes]

    return final_route



def closed_ortools_planner(agent_location, ego_assigned_tasks):
    """
    Takes the agent's current location and its assigned tasks, 
    and returns an ordered list of active_task indices to visit,
    optimized for a closed loop (returning to the start location).
    """
    # 1. Edge Case: No tasks assigned or only 1 task assigned
    if not ego_assigned_tasks:
        return []
    if len(ego_assigned_tasks) == 1:
        return [ego_assigned_tasks[0][0]]

    # 2. Build the locations list (Node 0 is the agent's start location)
    locations = [agent_location] + [task[1] for task in ego_assigned_tasks]

    # 3. Create Distance Matrix (True Euclidean for ALL edges)
    distance_matrix = {}
    for from_node in range(len(locations)):
        distance_matrix[from_node] = {}
        for to_node in range(len(locations)):
            if from_node == to_node:
                distance_matrix[from_node][to_node] = 0
            else:
                # Standard Euclidean distance back to ALL nodes, including Node 0
                dx = locations[from_node][0] - locations[to_node][0]
                dy = locations[from_node][1] - locations[to_node][1]
                distance_matrix[from_node][to_node] = int(math.hypot(dx, dy) * 1000)

    # 4. Standard OR-Tools Setup
    manager = pywrapcp.RoutingIndexManager(len(locations), 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return distance_matrix[from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.CHRISTOFIDES
    )
    
    duration = Duration()
    duration.FromMilliseconds(100)
    search_parameters.time_limit.CopyFrom(duration)

    # 5. Solve
    solution = routing.SolveWithParameters(search_parameters)

    if not solution:
        return [task[0] for task in ego_assigned_tasks]

    # 6. Parse and Map Output
    plan_output = []
    index = routing.Start(0)
    while not routing.IsEnd(index):
        plan_output.append(manager.IndexToNode(index))
        index = solution.Value(routing.NextVar(index))
        
    # plan_output looks like [0, 3, 1, 2]
    # The solver inherently knows it must return to 0, which is factored into the cost,
    # but IsEnd(index) stops the loop before appending the final 0.
    
    # We strip the first element (Node 0, the current location)
    route_nodes = plan_output[1:]
    
    # Map the local OR-Tools indices back to the active_task indices
    final_route = [ego_assigned_tasks[i - 1][0] for i in route_nodes]

    return final_route