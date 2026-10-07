import argparse
import os
import torch

def generate_dataset(no_cities, no_vehicles, batch_size, flag):
    os.makedirs(f'data/{flag}_data', exist_ok=True)

    if flag == 'training':
        for i in range(100):
            torch.save(torch.concat([
                torch.rand(size=[batch_size, no_cities, 2]), 
                (torch.rand(size=[batch_size, no_vehicles, 2]) * 0.01) + 0.49
                ], dim=1),
            f'./data/training_data/train_{no_cities}_{no_vehicles}_{batch_size}_{i}'
        )
        # # Can replace with to train only for multi-depot vrp without curriculum:
        # for i in range(10):
        #     torch.save(torch.rand(size=[batch_size, no_cities + no_vehicles, 2]), 
        #                f'./training_data/training_data_{no_cities}_{no_vehicles}_{batch_size}_{i}')

    elif flag == 'testing':
        torch.save(torch.concat([
                torch.rand(size=[batch_size, no_cities, 2]), 
                (torch.rand(size=[batch_size, no_vehicles, 2]) * 0.02) + 0.49
                ], dim=1),
            f'./data/testing_data/test_{no_cities}_{no_vehicles}_{batch_size}'
        )
        # # Can replace with to test only on multi-depot data:
        # torch.save(torch.rand(size=[batch_size, no_cities + no_vehicles, 2]),
        #            f'./testing_data/testing_data_{no_cities}_{no_vehicles}_{batch_size}')

    elif flag == 'validation':
        # 1. Calculate split sizes
        half_1 = batch_size // 2
        half_2 = batch_size - half_1  # Handles odd batch sizes safely

        # 2. Generate First Half (Random)
        data_random = torch.rand(size=[half_1, no_cities + no_vehicles, 2])

        # 3. Generate Second Half (Centered Vehicles)
        data_centered = torch.concat([
            torch.rand(size=[half_2, no_cities, 2]), 
            (torch.rand(size=[half_2, no_vehicles, 2]) * 0.02) + 0.49
        ], dim=1)

        # 4. Combine along Batch Dimension (dim=0)
        final_data = torch.cat([data_random, data_centered], dim=0)

        # 5. Save
        torch.save(
            final_data, 
            f'./data/validation_data/validate_{no_cities}_{no_vehicles}_{batch_size}'
        )

        # # Can replace with to validate on only multi-depot data:
        # torch.save(torch.rand(size=[batch_size, no_cities + no_vehicles, 2]), 
        #            f'./validation_data/validation_data_{no_cities}_{no_vehicles}_{batch_size}')

    else:
        print("Flag should be set to 'training', 'testing', or 'validation'.")


if __name__ == '__main__':
    # Set arguments from terminal
    parser = argparse.ArgumentParser(description="Generate vehicle routing dataset")
    
    parser.add_argument('--n_cities', type=int, default=50, help='# of cities')
    parser.add_argument('--n_vehicles', type=int, default=10, help='# of vehicles')
    parser.add_argument('--b_size', type=int, default=500, help='Batch size')
    parser.add_argument('--flag', type=str, default='testing', help='Dataset flag')
    
    args = parser.parse_args()

    torch.manual_seed(4)

    generate_dataset(args.n_cities, args.n_vehicles, args.b_size, args.flag)