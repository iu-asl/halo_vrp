import argparse
import os
import statistics
import torch
import wandb
import numpy as np

from graphs.build_graph import get_static_indices, build_batch_graph
from models.policy import Policy
from utils.validation import validate

def train(path, policy, batch_size, no_cities, no_vehicles, l_r, iterations, device):
    # prepare validation data
    validation_data = torch.load(f'./data/validation_data/validate_{no_cities}_{no_vehicles}_{batch_size}').to(device)

    # initialize a large 'best' result
    best_result = np.inf
    validation_results = []

    # create optimizer
    optimizer = torch.optim.Adam(policy.parameters(), lr=l_r)
    
    # pre-calculate static indices
    static_indices = get_static_indices(batch_size, no_cities, no_vehicles, device)
    k_neighbors = 5

    for itr in range(iterations):
        # load in data
        if itr < 2000:
            data = torch.load(f'./data/training_data/train_{no_cities}_{no_vehicles}_{batch_size}_{itr%100}').to(device)
            
        elif itr < 10000: # generate data on the fly for curriculum learning
            # Split batch size
            half_1 = batch_size // 2
            half_2 = batch_size - half_1
            
            # Part 1: Generated (Spread Logic)
            spread = (itr-2000) / (10000-2000)
            data_generated = torch.concat([
                torch.rand(size=[half_1, no_cities, 2]), 
                (torch.rand(size=[half_1, no_vehicles, 2]) - 0.5) * spread + 0.5,
            ], dim=1)

            # Part 2: Loaded from file
            # We load the full file (size: batch_size) and slice it to get 'half_2' items
            data_loaded_full = torch.load(f'./data/training_data/train_{no_cities}_{no_vehicles}_{batch_size}_{itr%100}')
            data_loaded = data_loaded_full[:half_2] 

            # Combine along Batch Dimension
            data = torch.cat([data_generated, data_loaded], dim=0).to(device)

        else:
            if itr == 10001:
                best_result = np.inf
            half_1 = batch_size // 2
            half_2 = batch_size - half_1 

            # 2. Generate First Half (Random)
            data_random = torch.rand(size=[half_1, no_cities + no_vehicles, 2])

            # 3. Generate Second Half (Centered Vehicles)
            data_centered = torch.concat([
                torch.rand(size=[half_2, no_cities, 2]), 
                (torch.rand(size=[half_2, no_vehicles, 2]) * 0.02) + 0.49
            ], dim=1)

            # 4. Combine along Batch Dimension (dim=0)
            data = torch.cat([data_random, data_centered], dim=0).to(device)

        # build batched graph
        batch_graph = build_batch_graph(data, static_indices, no_cities, no_vehicles, k_neighbors)

        # forward pass through GNN
        probs, logits = policy(batch_graph)
        actions, log_probs = policy.action_sample(probs, logits)

        # get reward for each batch
        length, imbalance = policy.get_cost(actions, data, no_cities, no_vehicles)
        if itr < 10000:
            cost = torch.tensor(length, device=device) #  + (0.1 * torch.tensor(imbalance, device=device))
        else:
            cost = torch.tensor(length, device=device) + (0.1 * torch.tensor(imbalance, device=device))

        # compute loss using batch-norm baseline
        baseline = (sum(cost) / batch_size) - 0.3
        loss = torch.mul(cost - baseline, log_probs.sum(dim=1)).sum()
        
        # optimize model
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if itr % 100 == 0:
            print('\nIteration:', itr)
        print(f'{sum(cost) / batch_size}')
        wandb.log({
            'cost': sum(cost) / batch_size,
            'makespan': sum(length) / batch_size,
            'imbalance': sum(imbalance) / batch_size
        }, step=itr)


        # validate and save best network
        if (itr+1) % 100 == 0:
            v_batch_graph = build_batch_graph(validation_data, static_indices, no_cities, no_vehicles, k_neighbors)
            validation_result = validate(validation_data, v_batch_graph, policy, no_cities, no_vehicles)
            wandb.log({'validation makespan': validation_result})
            if validation_result < best_result:
                torch.save(policy.state_dict(), path)
                print(f'Found better policy with validation result: {validation_result}')
                validation_results.append(validation_result)
                best_result = validation_result
    return validation_results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train the GNN policy network")
    
    # Define hyperparameters as terminal arguments
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--no_cities', type=int, default=100, help='# of cities')
    parser.add_argument('--no_vehicles', type=int, default=10, help='# of vehicles')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--iterations', type=int, default=30000, help='# of training iterations')
    parser.add_argument('--device', type=str, default=None, choices=['cpu', 'cuda'], 
                        help='Force device (cpu or cuda). Defaults to auto-detect.')

    args = parser.parse_args()

    # Set device
    if args.device:
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    torch.manual_seed(args.seed)

    # create graph metadata for policy
    metadata = (
        ['cities', 'vehicles'],
        [
            ('cities', 'near', 'cities'), 
            ('vehicles', 'clustered_with', 'vehicles'), 
            ('cities', 'seen_by', 'vehicles'),
        ]
    )


    policy = Policy(metadata=metadata, hidden_dim=64, out_dim=64).to(device)

    # To resume from a breakpoint with wandb. When resuming, do check hyperparameters like learning rate, best validation results
    path = f'./trained_networks/GNN_{args.no_cities}_{args.no_vehicles}_test.pth'
    if os.path.isfile(path):
        policy.load_state_dict(torch.load(path, map_location=torch.device(device)))
        id = '' # This should be the mission id in wandb
    else:
        id=''
    
    wandb.login(key='') # Login with wandb account key
    # start a new wandb run to track this script
    wandb.init(
        # set the wandb project where this run will be logged
        project="zvrp",
        # # set resume configuration
        id=id,
        resume='allow',     
        # track hyperparameters and run metadata
        config={
            'stage':'train',
            'optim':'REINFORCE',
            'baseline':'constant',
            'no_cities':args.no_cities,
            'no_vehicles':args.no_vehicles,
            'epochs':args.iterations,
            'seed':args.seed,
            'lr':args.lr
        }
    )
    print('run id:{}'.format(id))

    best_results = train(path, policy, args.batch_size, args.no_cities, args.no_vehicles, args.lr, args.iterations, device)
    
    print(min(best_results))
    wandb.finish()