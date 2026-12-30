# Fitting the Quotient of One Network to Another

Code, data and numerical results for the paper by Moses Boudourides and Anastasios Bezerianos.

Given a network G and a smaller network H, the code finds the partition of G whose quotient fits H best. The misfit is the sum of the distance between the quotient and H and of the two-path loss of the partition.

## Files

| Script | What it does | Output in `results/` | In the paper |
|---|---|---|---|
| `code/qnf.py` | criteria, search, random networks, bounds | – | Sections II–V |
| `code/01_verify.py` | checks of identities, bounds and search | `01_verify.json` | Section V-C |
| `code/02_prepare_data.py` | edge lists from the `networkdata` files | `data/*.csv` | Section VII-A |
| `code/03_synthetic.py` | recovery, size and power, running time | `03_*.csv` | Section VI, Fig. 2 |
| `code/04_social.py` | fits and tests for the social networks | `04_*` | Section VII |
| `code/05_eeg_fnirs.py` | EEG and fNIRS networks and tests (provisional settings) | `05_*` | Section VIII, Table III |
| `code/06_figures.py` | all figures | `figures/*.pdf`, `06_law_quotients.json` | Figs. 1–4 |
| `code/07_tables.py` | tables and numbers quoted in the text | `07_table.tex` | Tables I and II |

## Reproduce

Run from the top folder. The programs need Python 3.10 or later and Graphviz.

```
pip install -r requirements.txt
rm -f results/0[1-4]*
python code/01_verify.py
python code/03_synthetic.py
python code/04_social.py 3
python code/04_social.py 3 structural
python code/04_social.py 3 corrected
python code/04_social.py 3,2,4 corrected structural
python code/05_eeg_fnirs.py --networks
python code/06_figures.py
python code/07_tables.py
```

The seeds are fixed. On two processor cores the scripts 03 and 04 take several hours; both save as they go and resume when started again. Running times in `03_time.csv` depend on the machine.

`02_prepare_data.py` need not be run, because the edge lists are included. To repeat the EEG–fNIRS analysis from the recordings, download `EEG_01-26_MATLAB.zip` and `NIRS_01-26_MATLAB.zip` from https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/, unpack both into one folder, and run `python code/05_eeg_fnirs.py /path/to/folder`.

## Data sources

The social networks come from the R package [networkdata](https://github.com/schochastics/networkdata) (D. Schoch, MIT License), commit 5215940; the original studies are cited in the paper. `results/05_networks.npz` holds connectivity matrices computed from the recordings of Shin et al., Scientific Data 5, 180003 (2018), https://doi.org/10.1038/sdata.2018.3.
