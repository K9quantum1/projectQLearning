# MIT License
#
# Copyright (c) 2020 Gabriel Nogueira (Talendar)
# Copyright (c) 2023 Martin Kubovcik
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ==============================================================================

""" PyTorch implementation of DQN for Flappy Bird Gymnasium environment.
"""

from typing import Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
    _TORCH_ERROR = None
except (ImportError, OSError) as e:
    TORCH_AVAILABLE = False
    _TORCH_ERROR = str(e)
    # Create dummy classes when PyTorch is not available
    class nn:
        class Module:
            pass
        class Linear:
            def __init__(self, *args, **kwargs):
                pass
    class torch:
        class Tensor:
            pass
    class F:
        @staticmethod
        def relu(x):
            pass


class DQN(nn.Module):
    """Simple Deep Q-Network for Flappy Bird environment."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        """Initialize the DQN network.
        
        Args:
            state_dim: Dimension of the state/observation space.
            action_dim: Number of possible actions.
            hidden_dim: Size of hidden layer (default: 256).
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is not available. Please install it using:\n"
                "  pip install torch\n"
                f"Original error: {_TORCH_ERROR}"
            )
        super(DQN, self).__init__()
        
        self.action_dim = action_dim
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, x):
        """Forward pass through the network.
        
        Args:
            x: Input state tensor.
            
        Returns:
            Q-values for each action.
        """
        x = F.relu(self.fc1(x))
        return self.fc2(x)
    
    def get_action(
        self, 
        state: np.ndarray, 
        epsilon: float = 0.0,
        device = None
    ) -> int:
        """Select an action using epsilon-greedy policy.
        
        Args:
            state: Current state observation.
            epsilon: Exploration rate (0.0 = greedy, 1.0 = random).
            device: Device to run inference on (CPU or CUDA).
            
        Returns:
            Selected action.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Epsilon-greedy exploration
        if np.random.random() < epsilon:
            return np.random.randint(self.action_dim)
        
        # Convert state to tensor
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).unsqueeze(0).to(device)
        
        self.eval()
        with torch.no_grad():
            q_values = self.forward(state)
            action = q_values.argmax(dim=1).item()
        
        return action


class ReplayBuffer:
    """Experience replay buffer for DQN training."""
    
    def __init__(self, capacity: int = 10000):
        """Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store.
        """
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, state, action, reward, next_state, done):
        """Add a transition to the buffer.
        
        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode terminated.
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int):
        """Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample.
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones).
        """
        batch = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.buffer[i] for i in batch])
        
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )
    
    def __len__(self):
        """Return the current size of the buffer."""
        return len(self.buffer)


if __name__ == '__main__':
    if not TORCH_AVAILABLE:
        print("Error: PyTorch is not properly installed or has missing dependencies.")
        print(f"Error details: {_TORCH_ERROR}")
        print("\nPlease install PyTorch using one of the following methods:")
        print("\n1. Using Conda (Recommended for Windows):")
        print("   conda create -n flappy-bird python=3.10")
        print("   conda activate flappy-bird")
        print("   conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia")
        print("\n2. Using pip:")
        print("   CPU version: pip install torch")
        print("   CUDA version: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        print("\nIf you're on Windows and getting DLL errors, you may need:")
        print("  - Visual C++ Redistributables (https://aka.ms/vs/17/release/vc_redist.x64.exe)")
        print("  - Or use conda environment (see CONDA_SETUP.md)")
        exit(1)
    
    state_dim = 4
    action_dim = 2
    net = DQN(state_dim, action_dim)
    state = torch.randn(1, state_dim)
    output = net(state)
    print(output)
