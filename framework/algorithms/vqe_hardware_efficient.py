# ABOUTME: Builds hardware-efficient variational circuits for a molecular Hamiltonian.
# ABOUTME: Supports layered rotations, entanglers, optional reference preparation and noise.
"""
Hardware-Efficient VQE Implementation

VQE with hardware-efficient ansatz optimized for near-term quantum devices.
"""
import numpy as np
from typing import Optional, Any
import logging

import sys
sys.path.append('..')
from core.base_vqe import BaseVQE, VQEResult
from core.hamiltonian_loader import QubitHamiltonian

logger = logging.getLogger(__name__)


class HardwareEfficientVQE(BaseVQE):
    """
    Hardware-Efficient VQE implementation.
    
    Uses a hardware-efficient ansatz with alternating layers of
    single-qubit rotations and entangling gates.
    """
    
    parameter_period = 2 * np.pi

    def __init__(self,
                 hamiltonian: QubitHamiltonian,
                 n_layers: int = 4,
                 entangling_gate: str = "CNOT",
                 rotation_gates: str = "RY",
                 max_free_parameters: Optional[int] = None,
                 prepare_hf: bool = True,
                 **kwargs):
        """
        Initialize Hardware-Efficient VQE.
        
        Args:
            hamiltonian: QubitHamiltonian object
            n_layers: Number of variational layers
            entangling_gate: Type of entangling gate (CNOT, CZ, etc.)
            rotation_gates: Type of rotation gates. ``RY`` is the default
                (one angle per qubit per layer). ``RY_RZ`` is the Kandala
                et al. (2017) pair. ``full`` is RX, RY, and RZ.
                ``exchange`` replaces rotations and fixed entanglers with
                number-conserving two-wire excitations on occupation qubits.
            max_free_parameters: If set, only the first K rotation slots are
                variational; the remaining rotation gates are omitted (equal
                to fixing them at 0).  Lets the ansatz hit an exact parameter
                count (e.g. 10 / 50 / 100) instead of the next multiple of
                ``n_qubits * rotations_per_qubit``.  ``None`` keeps every slot.
            prepare_hf: If True (the default), prepare the Hartree-Fock
                determinant, or the contextual-subspace state when one is
                attached, before the rotation layers.  False starts from
                ``|0...0>``.
            **kwargs: Additional arguments passed to BaseVQE
        """
        super().__init__(hamiltonian, **kwargs)
        
        self.name = "hardware_efficient_vqe"
        self.description = "VQE with hardware-efficient ansatz"
        self.n_layers = n_layers
        self.entangling_gate = entangling_gate
        self.rotation_gates = rotation_gates
        self.max_free_parameters = max_free_parameters
        self.prepare_hf = prepare_hf
        
        # Will be set in build_ansatz
        self.device = None
        self.cost_fn = None
        
    def build_ansatz(self) -> Any:
        """Build the hardware-efficient ansatz circuit"""
        import pennylane as qml
        from core.backend_manager import analytic_energy, cached_analytic_energy, create_device
        
        n_qubits = self.n_qubits
        n_layers = self.n_layers
        
        # Calculate number of parameters based on rotation type
        exchange = self.rotation_gates == "exchange"
        if exchange:
            electrons = self.hamiltonian.molecule.n_electrons
            if not self.prepare_hf or self.hamiltonian.cs_initial_state is not None:
                raise ValueError("Exchange requires an unreduced Hartree-Fock occupation state")
            if electrons is None or not 0 < electrons < n_qubits:
                raise ValueError("Exchange requires occupied and vacant spin orbitals")
            # Interleave occupied and vacant wires so a partial first sweep
            # can move electrons throughout a half-filled register.
            from itertools import zip_longest
            pairs = zip_longest(range(electrons), range(electrons, n_qubits))
            ring = [wire for pair in pairs for wire in pair if wire is not None]
            rotations_per_qubit = 1
            self.parameter_period = 4 * np.pi
        elif self.rotation_gates == "RY":
            rotations_per_qubit = 1
        elif self.rotation_gates == "RY_RZ":
            rotations_per_qubit = 2
        else:  # full
            rotations_per_qubit = 3
        
        n_slots = n_qubits * rotations_per_qubit * (n_layers + 1)
        if self.max_free_parameters is None:
            n_free = n_slots
        else:
            n_free = int(self.max_free_parameters)
            if not 1 <= n_free <= n_slots:
                raise ValueError(
                    f"max_free_parameters={n_free} must be in [1, {n_slots}] "
                    f"for {n_qubits} qubits, {n_layers} layers, "
                    f"rotation_gates={self.rotation_gates}"
                )
        self.n_parameters = n_free
        gate_seq = {"RY": (qml.RY,), "RY_RZ": (qml.RY, qml.RZ)}.get(
            self.rotation_gates, (qml.RX, qml.RY, qml.RZ)
        )
        
        # Create device via backend manager
        self.device = create_device(self.backend_config)
        
        # Get Hamiltonian
        H = self.hamiltonian.to_pennylane()
        
        # Noise insertion callback (no-op for statevector)
        insert_noise = self.noise_inserter
        
        def rotate(params, qubit, slot):
            # Slots >= n_free are frozen at 0 (identity), i.e. omitted.
            for k, gate in enumerate(gate_seq):
                if slot + k < n_free:
                    gate(params[slot + k], wires=qubit)
            return slot + len(gate_seq)
        
        @qml.qnode(self.device)
        def circuit(params):
            param_idx = 0
            
            if self.prepare_hf:
                self._prepare_initial_state()
            
            if exchange:
                for slot in range(n_free):
                    left = slot % n_qubits
                    right = (left + 1) % n_qubits
                    qml.SingleExcitation(params[slot], wires=[ring[left], ring[right]])
                    if left == n_qubits - 1 and slot + 1 < n_free:
                        insert_noise()
                return qml.expval(H)

            # Initial rotation layer
            for qubit in range(n_qubits):
                param_idx = rotate(params, qubit, param_idx)
            
            # Variational layers
            for layer in range(n_layers):
                # Entangling layer
                if self.entangling_gate == "CNOT":
                    for i in range(n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
                    # Circular connectivity
                    if n_qubits > 2:
                        qml.CNOT(wires=[n_qubits - 1, 0])
                elif self.entangling_gate == "CZ":
                    for i in range(n_qubits - 1):
                        qml.CZ(wires=[i, i + 1])
                    if n_qubits > 2:
                        qml.CZ(wires=[n_qubits - 1, 0])
                
                # Rotation layer
                for qubit in range(n_qubits):
                    param_idx = rotate(params, qubit, param_idx)
                
                # Apply noise after each layer (no-op for statevector)
                insert_noise()
            
            return qml.expval(H)
        
        if not exchange:
            circuit.func.rotation_layout = lambda: self._rotation_layout(self.prepare_hf, self.entangling_gate)
        if self.rotation_gates == "RY" and self.device.name == "lightning.qubit" and not self.device.shots:
            from core.ordered_measurement import ordered_measurement

            circuit.func.state_measurement = ordered_measurement(n_qubits, H)
        self.cost_fn = circuit
        self._energy = analytic_energy(circuit, H)
        if (self.backend_config.backend_type == "statevector" and self.backend_config.n_shots == 0
                and self.device.name in ("default.qubit", "lightning.qubit")):
            self._energy = cached_analytic_energy(self._energy)
        entangler = "SingleExcitation" if exchange else self.entangling_gate
        logger.info(f"Built HW-efficient ansatz with {self.n_parameters} parameters "
                   f"({n_slots} rotation slots), "
                   f"{n_layers} layers, {entangler} entangling, "
                   f"prepare_hf={self.prepare_hf}, "
                   f"backend={self.backend_config.label}")
        
        return circuit
    
    def cost_function(self, parameters: np.ndarray) -> float:
        """Evaluate the cost function"""
        if self.cost_fn is None:
            raise RuntimeError("Must call build_ansatz() first")
        return float(self._energy(parameters))
    
    def get_initial_parameters(self) -> np.ndarray:
        """Small random angles on ``[-π/8, π/8]``.

        Fixed entanglers also act on the prepared state. Callers that pass ``initial_parameters`` to
        ``optimize`` replace this draw; the barren-plateau sweep does that
        so it can still compare ``random_uniform``.
        """
        return np.random.uniform(-np.pi / 8, np.pi / 8, self.n_parameters)
