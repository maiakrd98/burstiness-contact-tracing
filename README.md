# Understanding the burstiness of infectious diseases through contact tracing

Group 1: Maia Richards-Dinger, Delaney Coombes, and Gina Gersabeck

## Project description
The "burstiness" of an infectious disease describes how highly concentrated and variably timed infectiiousness is across individuals. This can impact superspreading and the effectiveness of different intervention strategies, but it is not well studied. Our project investigates how we can use contact tracing to better understand burstiness.

Contact tracing identifies the people an infected person spent time with in order to help slow the outbreak by testing and/or isolating those people and to help better understand how the disease spreads. However, most datasets include only the contacts who became infected and ignore everyone who was exposed and stayed healthy. We conducted a simulation study to investigate whether including the contacts that do not lead to infection improves our ability to infer the burstiness of a disease.

We use a simple contact process model in which an index case has a fixed number of contacts, $d$, that turn over at a fixed rate, $\lambda$, (with no repeat contacts), in order to simulate a time-varying contact network. We then simulate the spread of a disease with a given reproduction number, $R$, generation time distribution, $\text{Gamma}(\alpha, \beta)$, and burstiness $\psi$ across that network. After repeating that simulation $N$ times, we calculate the posterior distribution for the burstiness $\psi$ based on the simulated contact tracing data. We do this first with only the contacts that lead to infection and then with all contacts and compare the results.

## Installation and set up

First, open your Terminal and navigate to the directory that you want this repository to be located in. Then clone the repository by running
```
git clone https://github.com/maiakrd98/burstiness-contact-tracing.git
```

Next, navigate to the `burstiness-contact-tracing` folder by running 
```
cd burstiness-contact-tracing
```

Here, you will see all the files in the repository.

To set up the environment, first run this code to create the environment:
```
mamba env create -f environment.yml
```
Then activate the environment by running:
```
mamba activate swe4s-proj
```

This environment contains the correct python version (3.15), `numpy` and `pandas` for data management and calculations, `scipy` for probability distributions and other useful functions, `matplotlib` and `networkx` for plotting, `wget` for running the functional test file, and `pycodestyle` for checking that python code is compliant with the PEP 8 style guide,.

## Usage
   
To reproduce our simulation results and figures run the following code from the main directory of the repository:
(explain parameters)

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
This should take several minutes and will also print the infered mean $\psi$ estimates for each value in psi_list to the terminal. If you would like it to print progress updates as it runs, you can add `--print_prog True` to the end. We chose the parameters ($\alpha = 2.39$, $\beta = 0.336$, $R = 6$) based on SARS-CoV2 Omicron.
   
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
| `--print_prog` | `bool` | Whether or not to print progress updates as the code runs. Optional, defaults to False. |
   
This generates contact times from our contact process software and uses the infection process code to generate infections. It saves a contact network animation to figures/contact_network.gif. Then it simulates infection outcomes and timing, and saves an infection network animation to figures/infection_network.gif. Then it calculates the posterior distribution for each psi value and uses that to infer the mean psi estimated psi value using the simulated contact tracing data once with only contacts that lead to infection and once using all contacts. 

## Testing

1. To run all unit tests, run the following code from the main directory of the repository:

   ```
   python -m unittest discover -s tests/unit
   ```
   This should show that 158 tests passed.

2. To run functional tests run the following code from the main directory of the repository:

   ```
   bash tests/func/test_run_simulation.sh
   ```
   This should show that 51 tests passed.

These tests, along with pycodestyle, also run automatically as a github action anytime you push to the remote repository or submit a pull request. This is controlled through the `test.yml` file in the `.github/workflows` directory.

## Results

When running the simulation above the following figures are created:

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

We see that the infection times roughly follow the specified gamma distribution, which validates that our simulation is working well.

**Infection times by inference case for each psi value:**
| psi = 0.1 | psi = 0.5 | psi = 0.9 |
| :---: | :---: | :---: |
| <img src="figures/inf_time_by_case_psi=0.1.png" alt="Infection times by inference case psi =0.1" width="100%" /> | <img src="figures/inf_time_by_case_psi=0.5.png" alt="Infection times by inference case psi =0.5" width="100%" /> | <img src="figures/inf_time_by_case_psi=0.9.png" alt="Infection times by inference case psi =0.9" width="100%" /> |

We see that new infections are more clumped by index case for lower $\psi$ (higher burstiness) levels, as expected.

**Finding the infection tuning parameter for each psi value:**
| psi = 0.1 | psi = 0.5 | psi = 0.9 |
| :---: | :---: | :---: |
| <img src="figures/b_vs_R_psi=0.1.png" alt="Infection tuning parameter psi=0.1" width="100%" /> | <img src="figures/b_vs_R_psi=0.5.png" alt="Infection tuning parameter psi=0.5" width="100%" /> | <img src="figures/b_vs_R_psi=0.9.png" alt="Infection tuning parameter psi=0.9" width="100%" /> |

**Estimated psi value using only contacts that resulted in infection (positive contacts)**
| psi = 0.1 | psi = 0.5 | psi = 0.9 |
| :---: | :---: | :---: |
| <img src="figures/pos_contacts_psi_posterior_dist_psi=0.1.png" alt="Positive contacts_psi=0.1" width="100%" /> | <img src="figures/pos_contacts_psi_posterior_dist_psi=0.5.png" alt="Positive contacts_psi=0.5" width="100%" /> | <img src="figures/pos_contacts_psi_posterior_dist_psi=0.9.png" alt="Positive contacts_psi=0.9" width="100%" /> |

We see that using only contacts that resulted in a new infection results in estimates of $\psi$ that are not very good, especially for smaller $\psi$ values.

**Estimated psi value using all contacts**
| psi = 0.1 | psi = 0.5 | psi = 0.9 |
| :---: | :---: | :---: |
| <img src="figures/all_contacts_psi_posterior_dist_psi=0.1.png" alt="All contacts psi = 0.1" width="100%" /> | <img src="figures/all_contacts_psi_posterior_dist_psi=0.5.png" alt="All contacts psi = 0.5" width="100%" /> | <img src="figures/all_contacts_psi_posterior_dist_psi=0.9.png" alt="All contacts psi = 0.9" width="100%" /> |

We see that using all contacts results in estimates of $\psi$ that are significantly better than those using only contacts that resulted in a new infection!

## Summary

In this project we addressed the following question: How can we use contact tracing, including contacts that don’t result in an infection, to better understand the burstiness of infectious disease? 

We found that the estimates of burstiness ($\psi$) are improved when all contacts are examined, instead of just positive contacts that lead to infections. This provides support for recording contacts that do not result in new infections in future contact tracing studies in order to better understand burstiness. However, our project uses a very simple (and unrealistic) contact model, does not account for imprecise contact tracing and testing, and only examines the results for one set of parameters, so there is certainly more work to be done. 

## Project layout
```
src/contact_process.py         Simulates the process to generate the contacts of an index case
src/infection_process.py       Simulates the infection process over a given set of contacts
src/infer_parameters.py        Performs inference of psi from simulated data
src/make_figues.py             Functions to create and save the figures
src/run_simulation.py          Runs the whole simulation, inference, and plotting process
tests/unit                     Unit testing for the functions in contact_process.py, 
                               infection_process.py, and infer_parameters.py
tests/func                     Functional tests for run_simulation.py
figures/                       Our results figures
environment.yml                The mamba environment to use
```
