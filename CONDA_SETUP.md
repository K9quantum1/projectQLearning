# Conda Environment Setup for Flappy Bird Gymnasium

## Quick Setup

1. **Create the conda environment:**
   ```bash
   conda env create -f environment.yml
   ```

2. **Activate the environment:**
   ```bash
   conda activate flappy-bird-gymnasium
   ```

3. **Install the package in development mode:**
   ```bash
   pip install -e .
   ```

## Manual Setup (Alternative)

If you prefer to set up manually:

1. **Create a new conda environment:**
   ```bash
   conda create -n flappy-bird-gymnasium python=3.10
   conda activate flappy-bird-gymnasium
   ```

2. **Install PyTorch with CUDA support:**
   ```bash
   conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
   ```

   Or for CPU-only version:
   ```bash
   conda install pytorch torchvision torchaudio cpuonly -c pytorch
   ```

3. **Install other dependencies:**
   ```bash
   conda install numpy gymnasium pygame matplotlib -c conda-forge
   ```

4. **Install the package:**
   ```bash
   pip install -e .
   ```

## Verify Installation

Test that PyTorch works:
```bash
python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Test the DQN module:
```bash
python flappy_bird_gymnasium/dqn.py
```

## Troubleshooting

- If you get DLL errors, make sure you're using the conda environment: `conda activate flappy-bird-gymnasium`
- If CUDA is not available, you can use the CPU-only version of PyTorch
- To remove the environment: `conda env remove -n flappy-bird-gymnasium`

