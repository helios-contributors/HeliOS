"""
Nexus-Entropy: Full Nexus runtime with entropy-modulated WTP.

This is identical to NexusRuntime except agents are initialized with
alpha_entropy > 0, enabling novelty-aware bidding where high-entropy
images get WTP boost.

WTP = V_base * (1 + alpha_entropy * entropy)

With alpha_entropy=0.1, max-entropy images (entropy=1.0) get 10% WTP boost.
"""

# Nexus-Entropy uses the same runtime as Nexus
# The difference is in agent initialization (alpha_entropy parameter)
from src.systems.nexus import NexusRuntime

# Alias for clarity - this is the entropy-aware variant
NexusEntropyRuntime = NexusRuntime

# Note: The simulator distinguishes nexus vs. nexus_entropy by passing
# different alpha_entropy values when creating TaskAgents:
# - nexus: TaskAgent(..., alpha_entropy=0.0)
# - nexus_entropy: TaskAgent(..., alpha_entropy=0.1)
