import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, GATConv, HeteroConv, Linear
from torch_geometric.utils import to_dense_batch


class HeteroCityVehicleNet(torch.nn.Module):
    def __init__(self, metadata, hidden_dim, out_dim):
        super().__init__()
        self.training = True

        # 1. Separate input projections
        self.linear_dict = torch.nn.ModuleDict()

        for node_type in metadata[0]:
            # can modify in_dim if more features get added (e.g., demand, capacity)
            if node_type == 'vehicles':
                in_dim = 3
            else:
                in_dim = 2
            self.linear_dict[node_type] = Linear(in_dim, hidden_dim)

        # 2. Define MLPs for GINConv
        def gin_mlp():
            return nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )

        # 3. Create HeteroConv Layers
        self.conv1 = HeteroConv({
            ('cities', 'near', 'cities'): GINConv(gin_mlp(), train_eps=True),
            ('vehicles', 'clustered_with', 'vehicles'): GINConv(gin_mlp(), train_eps=True),
            ('cities', 'seen_by', 'vehicles'): GATConv(hidden_dim, hidden_dim, heads=4, concat=False, add_self_loops=False),
        }, aggr='mean')

        self.norm_cities = nn.LayerNorm(hidden_dim)
        self.norm_vehicles = nn.LayerNorm(hidden_dim)

        # 4. Output decoder
        self.cities_out_proj = Linear(hidden_dim, out_dim)
        self.vehicles_out_proj = Linear(hidden_dim, out_dim)

        self.temperature = nn.Parameter(torch.ones(1)) # including temperature for softmax()

    def forward(self, x_dict, edge_index_dict, batch_dict):
        """
        x_dict: Dictionary of node features {node_type: [num_nodes, features]}
        edge_index_dict: Dictionary of edge indices
        batch_dict: Dictionary {node_type: batch_vector}
                    e.g., {'cities': [0,0,0,1,1,1...], 'vehicles': [0,0,1,1...]}
        """
        # 1. Project inputs to the hidden dimension
        x_dict_out = {}
        for node_type, x in x_dict.items():
            x_dict_out[node_type] = self.linear_dict[node_type](x)
        
        x_dict = x_dict_out

        # 2. Pass through conv layer
        x_dict = self.conv1(x_dict, edge_index_dict)

        # apply nonlinearity
        x_dict = {key: F.relu(x) for key, x in x_dict.items()}

        x_dict['cities'] = self.norm_cities(x_dict['cities'])
        x_dict['vehicles'] = self.norm_vehicles(x_dict['vehicles'])

        # 3. Project to output space
        cities_out = self.cities_out_proj(x_dict['cities'])
        vehicles_out = self.vehicles_out_proj(x_dict['vehicles'])

        # converting to dense batches for probability matrices
        c_dense, c_mask = to_dense_batch(cities_out, batch_dict['cities'])
        v_dense, v_mask = to_dense_batch(vehicles_out, batch_dict['vehicles'])

        # 5. Batch matrix multiplication
        logits = torch.bmm(v_dense, c_dense.transpose(1,2)) # (B, V, D) @ (B, C, D)^T -> (B, V, C)
        logits = logits / self.temperature

        # 6. Mask invalid connections and apply softmax
        mask = v_mask.unsqueeze(2) * c_mask.unsqueeze(1)
        logits = logits.masked_fill(~mask, float('-inf'))

        probs = F.softmax(logits, dim=2) # shape: [batch_size, no_vehicles, no_cities]

        return probs, logits

