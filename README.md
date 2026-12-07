# Burstiness Contact Tracing

Group 1: Maia Richards-Dinger, Delaney Coombes, and Gina Gersabeck

## Project Description:

Contact tracing identifies the people a infected person spent time with, but most models use only the contacts who became infected and ignore everyone who was exposed and stayed healthy. Our project simulates an outbreak in which each person has a fixed number of contacts that are gradually replaced over time, and it records all contacts, infectious or not. We ask how “burstiness”, meaning how strongly a person’s infectiousness is concentrated in short bursts rather than spread out evenly over time, affects what contact tracing can tell us about an outbreak. We compare simulated outbreaks of different burstiness to see whether, and how, the two are connected.

Our project currently includes a contact simulation file and an infection process file which collectively model the probability of a person being infected based on their contact time with our index case. During the contact simulation we track the length of each contact of the index case which always has d contacts for simplicity. In the infection model we calculate the infectiousness distribution based on our burstiness value and use the distribution to calculate the probability of infection for each contact to model infections using contact tracing.

## Usage:

1. Setup the enviorment by running:

   ```
   mamba env create -f environment.yml
   ```
   Then run:
   ```
   mamba activate swe4s-proj
   ```
   
2. To reproduce our simulation results and figure run the following code from the main directory of the repository:

   ```
   python src/run_simulation.py \
    --N 100 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 6 \
    --psi_list 0.1 0.5 0.9 \
    --seed 3141592 \
    --n_psi 50 \
    --max_b 10 \
    --num_b 100
    ```
   
    Arguments
    ----------

| Argument | Type | Description |
| :--- | :--- | :--- |
| `--N` | `int` | Number of index cases to simulate (positive integer). |
| `--d` | `int` | Number of simultaneous contacts for each index case (positive integer). |
| `--lam` | `float` | Turnover rate ($\lambda$) at which index case contacts are replaced by new contacts (positive number). |
| `--t_max` | `float` | Simulation duration; time until the simulation stops (positive number). |
| `--alpha` | `float` | Shape parameter of the overall generation time distribution. |
| `--beta` | `float` | Rate parameter of the overall generation time distribution. |
| `--R` | `float` | Reproduction number. |
| `--psi_list` | `float` (`nargs='+'`) | One or more burstiness ($\psi$) values to simulate (space-separated, e.g., `0.1 0.5 0.9`). |
| `--n_psi` | `int` | Number of $\psi$ grid points used for the posterior distribution. |
| `--max_b` | `float` | Maximum infectiousness tuning parameter ($b$) value used in the $b$ vs. $R$ plot. |
| `--num_b` | `int` | Number of $b$ values evaluated for the $b$ vs. $R$ plot. |
| `--seed` | `int` | Random seed for reproducibility. |
   
   
This generates contact times from our contact process software and uses the infection process code to generate infections. It saves a contact network animation to .../figures/contact_network.gif. Then it simulates infection outcomes and timing, and saves an infection network animation to ../figures/infection_network.gif. Then it calculates the posterior distribution for each psi value and uses that to infer the mean psi estimated psi value using the simulated contact tracing data once with only contacts that lead to infection and once using all contacts. 

## Testing

Unit tests, functional tests, and pycodestyle are automatically run using continuous integration when there is a push or pull request. 

1. To run unit tests run the following code from the main directory of the repository:

   ```
   python -m unittest tests/unit
   ```
   This should show that 123 tests passed

2. To run functional tests run the following code from the main directory of the repository:

   ```
   bash tests/func/test_run_simulation.sh
   ```

## Results

When running the simulation above the following figures were created:

**Contact Network GIF:** <br>
<img src="figures/contact_network.gif" alt="Contact Network gif" width="35%" />

**Infection Network GIF for psi = 0.1, 0.5, and 0.9**
| psi = 0.1 | psi = 0.5 | psi = 0.9 |
| :---: | :---: | :---: |
| <img src="figures/infection_network_psi=0.1.gif" alt="Infection Network for psi=0.1 gif" width="100%" /> | <img src="figures/infection_network_psi=0.5.gif" alt="Infection Network for psi=0.5 gif" width="100%" /> | <img src="figures/infection_network_psi=0.9.gif" alt="Infection Network for psi=0.9 gif" width="100%" /> |

**Infection time histograms for each psi value:**
| psi = 0.1 | psi = 0.5 | psi = 0.9 |
| :---: | :---: | :---: |
| <img src="figures/infection_time_histogram_psi=0.1.png" alt="Infection time histogram psi = 0.1" width="100%" /> | <img src="figures/infection_time_histogram_psi=0.5.png" alt="Infection time histogram psi = 0.5" width="100%" /> | <img src="figures/infection_time_histogram_psi=0.9.png" alt="Infection time histogram psi = 0.9" width="100%" /> |

**Infection times by inference case for each psi value:**
| psi = 0.1 | psi = 0.5 | psi = 0.9 |
| :---: | :---: | :---: |
| <img src="figures/inf_time_by_case_psi=0.1.png" alt="Infection times by inference case psi =0.1" width="100%" /> | <img src="figures/inf_time_by_case_psi=0.5.png" alt="Infection times by inference case psi =0.5" width="100%" /> | <img src="figures/inf_time_by_case_psi=0.9.png" alt="Infection times by inference case psi =0.9" width="100%" /> |

**Finding the infection tuning parameter for each psi value:**
| psi = 0.1 | psi = 0.5 | psi = 0.9 |
| :---: | :---: | :---: |
| <img src="figures/b_vs_R_psi=0.1.png" alt="Infection tuning parameter psi=0.1" width="100%" /> | <img src="figures/b_vs_R_psi=0.5.png" alt="Infection tuning parameter psi=0.5" width="100%" /> | <img src="figures/b_vs_R_psi=0.9.png" alt="Infection tuning parameter psi=0.9" width="100%" /> |

**Estimated psi value using only contacts that resulted in infection (positive contacts)**
| psi = 0.1 | psi = 0.5 | psi = 0.9 |
| :---: | :---: | :---: |
| <img src="figures/pos_contacts_psi_posterior_dist_psi=0.1.png" alt="Positive contacts_psi=0.1" width="100%" /> | <img src="figures/pos_contacts_psi_posterior_dist_psi=0.5.png" alt="Positive contacts_psi=0.5" width="100%" /> | <img src="figures/pos_contacts_psi_posterior_dist_psi=0.9.png" alt="Positive contacts_psi=0.9" width="100%" /> |

**Estimated psi value using all contacts**
| psi = 0.1 | psi = 0.5 | psi = 0.9 |
| :---: | :---: | :---: |
| <img src="figures/all_contacts_psi_posterior_dist_psi=0.1.png" alt="All contacts psi = 0.1" width="100%" /> | <img src="figures/all_contacts_psi_posterior_dist_psi=0.5.png" alt="All contacts psi = 0.5" width="100%" /> | <img src="figures/all_contacts_psi_posterior_dist_psi=0.9.png" alt="All contacts psi = 0.9" width="100%" /> |


In this project we addressed the following question: How can we use contact tracing, including contacts that don’t result in an infection, to better understand the burstiness of infectious disease? 
We found that the infection time histograms roughly match the gamma distribution, and the infection times are more bunched with burstier infections which was is the expected behavior for "burstier" infections. Additionally, inferences and predictions of burstiness are improved when all contacts are examined, instead of just positive contacts that lead to infections. Inference performs best for higher psi values for the cases that we tried.
