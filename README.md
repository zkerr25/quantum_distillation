# Entanglement Distillation Through the Recurrence Protocol

## Overview

This project explores the recurrence entanglement distillation protocol descrbied by Bennett et al. in *Mixed-state entanglement and quantum error correction* (1996).

The goal of entanglement distillation is to take initially noisy, low-fidelity entangled pairs and use local operations, measurements, and classical communication to create a smaller group of high-fidelity pairs. 

This project walks through the protocol, using theoretical predictions alongside a Qiskit simulation of the protocol. It also implements a larger-scale Monte Carlo simulation of the protocol.

## Structure

The project is organized into 5 notebooks, starting with the foundations of the recurrence protocol and ending with the quantum and Monte-Carlo simulations. A more detailed description of the project and notebooks is in [01_overview](notebooks/01_overview.ipynb). 


| Notebook | Description  | 
| -------- | -------- | 
| [01_overview.ipynb](notebooks/01_overview.ipynb)   | Introduces the recurrence protocol, more details about the project, assumptions, and basic background information.     |
| [02_entanglement_measures. ipynb](notebooks/02_entanglement_measures.ipynb)    | Introduces the fully entangled fraction and entanglement of formation alongside their implementations.     | 
| [03_operations.ipynb](notebooks/03_operations.ipynb) | Describes the unilateral and bilateral operations used in the recurrence protocol, specifically on Bell state inputs. |
| [04_recurrence_single_round.ipynb](notebooks/04_recurrence_single_round.ipynb) | Simulates a single round of the recurrence protocol using Qiskit, state vectors, and density matrices. |
[05_label_recurrence_sim.ipynb](notebooks/05_label_recurrence_sim.ipynb) | Plots figures from the Monte-Carlo simulation of the protocol with theoretical predictions. |


## Requirements

This project uses Python 3, Qiskit, and several scientific computing simulation libraries. All required Python packages and their versions are listed in [requirements.txt](requirements.txt).

## Assumptions

All inputs are assumed to be Bell diagonal Werner states. The project also assumes ideal quantum operations; noise in quantum gates is not modeled.

The Monte-Carlo simulation uses two-bit Bell state labels instead of quantum state evolution for better efficiency.

## References

All references used throughout this project are listed in [references.md](references.md).
