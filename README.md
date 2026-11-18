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
   
2. To run an example simulation rule the code from the main directory of the repository:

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
    This generates contact times from our contact process software and uses the infection process code to generate infections. This command should print a date frame with the id of the patient, when they were in contact with the infected person, if they are infected, and if so for how long.

3. To run unit tests run the following code from the main directory of the repository:

   ```
   python -m unittest discover -s tests/unit
   ```
   This should show that 29 tests passed

   
   
   