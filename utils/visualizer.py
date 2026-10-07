import matplotlib.pyplot as plt
import torch

class VRPVisualizer:
    def __init__(self, no_vehicles):
        # Set up the figure and axis
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.waiting = True
        
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        
        # Initialize an empty history dictionary for each vehicle
        self.history = {i: {'x': [], 'y': []} for i in range(no_vehicles)}
        
    def on_key(self, event):
        # Unblock the simulation loop if the spacebar is pressed
        if event.key == ' ':
            self.waiting = False

    def plot_frame(self, vehicle_locations, active_tasks, agent_routes, task_id_to_coords, step_idx):
        self.ax.clear()
        self.ax.set_title(f"Online VRP Step: {step_idx} | Press SPACE to advance")
        
        # 1. Plot Active Tasks
        if len(active_tasks) > 0:
            self.ax.scatter(active_tasks[:, 0], active_tasks[:, 1], c='gray', s=20, label='Pending Tasks', alpha=0.6)

        # 2. Update History and Plot Vehicles
        for v_idx, v_loc in enumerate(vehicle_locations):
            # Extract floats from the PyTorch tensors
            v_x, v_y = v_loc[0].item(), v_loc[1].item()
            
            # Append current position to this vehicle's history
            self.history[v_idx]['x'].append(v_x)
            self.history[v_idx]['y'].append(v_y)
            
            # Plot the historical trajectory line
            line, = self.ax.plot(self.history[v_idx]['x'], self.history[v_idx]['y'], linestyle='-', linewidth=2, alpha=0.5)
            agent_color = line.get_color()
            
            # Plot the vehicle's current position
            self.ax.scatter(v_x, v_y, marker='s', s=50, zorder=5, color=agent_color, label=f'Agent {v_idx}')
            
            # Plot future tasks
            route = agent_routes.get(v_idx, [])
            if route:    
                target_id = route[0]
                target_loc = task_id_to_coords[target_id]
                self.ax.plot([v_x, target_loc[0]], [v_y, target_loc[1]], linestyle='--', color=agent_color, alpha=0.3)

        self.ax.set_xlim(-0.05, 1.05)
        self.ax.set_ylim(-0.05, 1.05)
        
        self.ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
        self.fig.tight_layout()
        
        self.fig.canvas.draw()
        
        # 3. Block the simulation until the spacebar is pressed
        self.waiting = True
        while self.waiting:
            plt.pause(0.01)



def plot_routes(data, plan_out, title="VRP Solution"):
    """
    data: Tensor or Array of shape (num_cities, 2) containing coordinates.
    plan_out: List of lists, where each inner list is the sequence of node indices for a vehicle.
    """
    
    # Convert tensor to numpy if necessary
    if isinstance(data, torch.Tensor):
        coords = data.cpu().numpy()
    else:
        coords = data
        
    # Create a new figure
    plt.figure(figsize=(10, 8))
    
    # Use a colormap to generate distinct colors for each vehicle
    colors = plt.cm.get_cmap('tab10', len(plan_out))
    
    # Plot the routes
    for vehicle_id, route in enumerate(plan_out):
        if not route: continue # Skip unused vehicles
            
        # Extract x and y coordinates for the nodes in this route
        route_coords = coords[route]

        # Plot the path (lines connecting specific nodes)
        plt.plot(route_coords[:, 0], route_coords[:, 1], 
                 marker='o', 
                 markersize=4, 
                 color=colors(vehicle_id), 
                 label=f'Vehicle {vehicle_id}',
                 alpha=0.8)
        
        # # Add arrows to indicate direction (optional, but helpful)
        # for i in range(len(route) - 1):
        #     plt.arrow(route_coords[i, 0], route_coords[i, 1], 
        #               route_coords[i+1, 0] - route_coords[i, 0], 
        #               route_coords[i+1, 1] - route_coords[i, 1], 
        #               head_width=0.02, length_includes_head=True, 
        #               color=colors(vehicle_id), alpha=0.6)

    plt.title(title)
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()