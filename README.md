# burstiness-contact-tracing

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
   
2. To run one index case simulation, run the code from the main directory of the repository:

   ```
   python src/run_simulation.py \
    --d 6 \
    --lam 1 \
    --t_max 10 \
    --alpha 2 \
    --beta 1 \
    --psi 0.1 \
    --b 2 \
    --seed 0
    ```
   
    Arguments
    ----------
    d : int
        Number of simultaneous contacts of node 0.
        This must be a positive integer.
    lam : float
        Turnover rate (lambda) which contacts are replaced by new contacts.
        This must be a positive number.
    t_max : float
        Length of time till the simulation is stopped.
        This must be a positive number.
    alpha : float
        Shape parameter of the overall generation time distribution
   beta : float
        Rate parameter of the overall generation time distribution
   psi : float
        burstiness parameter
   b : float
        Infectiousness tuning parameter
   seed : int
        Random seed for reproducibility
   
   
    This generates contact times from our contact process software and uses the infection process code to generate infections. It saves a contact network animation to .../figures/contact_network.gif. Then it simulates infection outcomes and timing and prints the DataFrame to the terminal and saves an infection network animation to ../figures/infection_network.gif. 

**Note: Running .... will take a lot of time**

3. To run unit tests run the following code from the main directory of the repository:

   ```
   python -m unittest tests/unit
   ```
   This should show that 123 tests passed

4. To run functional tests...

## Results

When we ran it ____ found ____

   
   