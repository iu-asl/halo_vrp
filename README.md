# Heterogeneous Allocation via Localized Observations for the Vehicle Routing Problem

[![Venue: IROS 2026](https://img.shields.io/badge/Venue-IROS%202026-blue.svg)](#)
[![arXiv](https://img.shields.io/badge/arXiv-2609.38760-b31b1b.svg)](https://arxiv.org/abs/2609.38760)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<!-- ![Teaser Image or GIF](docs/teaser.gif)
*Caption: A brief description of what is happening in the teaser image or GIF.* -->

## 📖 About
This repository contains the official implementation for the paper **"HALO: Heterogeneous Allocation via Localized Observations for the Vehicle Routing Problem"**, published at the International Conference on Intelligent Robots and Systems (IROS) 2026.

Scalable robotic fleets have become increasingly popular for various applications such as package delivery, warehouse management, and military operations. Prior fleet control algorithms solve centralized routing problems with up to 1,000 tasks in controlled environments, yet they fail to consider realistic constraints such as limited observation and communication ranges typical of decentralized fleets. Thus, deploying existing fleet control algorithms into real-world settings is currently infeasible. To tackle this, we propose Heterogeneous Allocation via Localized Observations (HALO) to solve the Vehicle Routing Problem (VRP). HALO is a hybrid method that splits the VRP into allocation and routing portions to provide onboard, real-time solutions to robots in dynamic environments.

**Links:**
* 📄 [Read the paper on arXiv](https://arxiv.org/abs/2609.38760)
* 🌐 [Lab Website](https://aerosyslab.com/index.html)
<!-- 
* 🌐 [Project Website (Optional)](#)
* 📺 [Video Presentation (Optional)](#) 
-->

---
---

## ⚙️ Prerequisites
We used the following set up during training and testing of HALO.
* OS: Ubuntu 22.04
* Python: 3.8.20
* Conda: 25.5.1

## 🛠️ Installation
Clone this repository and install the required dependencies:

```bash
# Clone the repository
git clone https://github.com/iu-asl/halo_vrp.git
cd halo_vrp

# Create a virtual environment
## Either:
conda create -n haloenv python=3.8.20
conda activate haloenv
## OR:
python3.8 -m venv haloenv
source haloenv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---
---

## 📊 Dataset Generation
Instead of hosting a large dataset, we provide scripts to generate the custom dataset used in our experiments. 

To create your own dataset for training, run the following commands:

```bash
python -m utils.generate_dataset --n_cities 100 --n_vehicles 10 --b_size 512 --flag training

python -m utils.generate_dataset --n_cities 100 --n_vehicles 10 --b_size 512 --flag validation
```

To create your own dataset for testing, run the following command:
```bash
python utils/generate_dataset.py --n_cities 50 --n_vehicles 10 --b_size 500 --flag testing
```

Note: 
* `train.py` expects training and validation sets to have the same city, vehicle, and batch size arguments.

---
---

## 🚀 Usage

### Testing with the Pre-trained Model
We have included a single, pre-trained model checkpoint in the `trained_networks/` directory for quick evaluation. To test this model on sample routing problems:

```bash
python -m main.offline_test --method BOTH --device cpu --model_path ./trained_networks/GNN_100T_10R_64HD.pth
```

Notes:
* Set the test cases below configuration args. Requires a test dataset of the corresponding city, vehicle, and batch size values.
* To plot the model's routing solutions, add `--plot True` to the list of arguments.

You can also test the pre-trained model on the online version of the vehicle routing problem. To test this model on sample routing problems:

```bash
python -m main.online_test
```

Notes:
* Set preferred observation and communication ranges within the test function.

### Training a New Model
Once you have generated your dataset, you can also train your own model from scratch. We use wandb to monitor the training of models. 

```bash
# Log in to wandb
wandb login
```

You can set manually set the wandb project and id in `train.py`.

Use the following command to begin training:

```bash
python -m main.train --no_cities 100 --no_vehicles 10 --batch_size 512 --device cuda
```

---
---

## 📸 Results
Here are some qualitative results from our static VRP experiments:
<figure class="side-by-side">
  <figcaption>
    <h3>Single depot VRP with 50 tasks and 10 robots</h3>
  </figcaption>
  <img src="images/50_10.svg" width="80%" alt="Static 50T 10R">
</figure>
<figure class="side-by-side">
  <figcaption>
    <h3>Multi depot VRP with 100 tasks and 10 robots</h3>
  </figcaption>
  <img src="images/100_10.svg" width="80%" alt="Static 100T 10R">
</figure>
<figure class="side-by-side">
  <figcaption>
    <h3>Single depot VRP with 1000 tasks and 10 robots</h3>
  </figcaption>
  <img src="images/1000_10.svg" width="80%" alt="Static 1000T 10R">
</figure>

---
---

## 📝 Citation
If you find our work or this code useful in your research, please consider citing our paper:

```bibtex
@inproceedings{meighan2026,
  author    = {Meighan, Andrew and Kim, Hyungsub and Dantsker, Or},
  title     = {{HALO: Heterogeneous Allocation Via Localized Observations for the Vehicle Routing Problem}},
  booktitle = {2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2026},
}
```

---
---

## ✉️ Corresponding Author
Andrew Meighan: `[ameighan@iu.edu]`.

---
---