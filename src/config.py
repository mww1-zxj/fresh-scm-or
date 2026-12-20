import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "config.json")))
SEED = CFG["seed"]; UNIT_SCALE = CFG["unit_scale"]
STORE_IDS = CFG["store_ids"]; CITY_ID = CFG["city_id"]; N_SKU = CFG["n_sku"]
N_FDC = 3; CORE = slice(6, 22); CORE_HOURS = 16
EPOCH_HOURS = 4; EPOCHS_PER_DAY = 4; HORIZON = 4  # MPC horizon epochs (1 core day)
LANES = [(0,1,0.8,8.0,0.6),(1,0,0.8,8.0,0.6),(1,2,1.2,8.0,0.6),
         (2,1,1.2,8.0,0.6),(0,2,2.0,10.0,0.8),(2,0,2.0,10.0,0.8)]
MIN_SHIPMENT = 20; MAX_SHIPMENT = 500
FDC_CAPACITY = np.array([2600, 2400, 2200])
DC_CAP_PER_EPOCH = 1500
HOLDING_RATE = 0.004; WASTE_DISPOSAL = 0.3; SHORTAGE_PENALTY_MULT = 3.0  # incl. customer-loss; sensitivity grid varies it
TERMINAL_CREDIT = 0.7
TRAIN_DAYS = 60; SELECT_END = 75; N_DAYS = 90
AGE_BUCKETS = 7  # remaining-epoch buckets r=1..6 + long; single source of truth
                 # shared by Simulator.age_profile, ORModel.B and the docs
SAFETY_Z = 0.8   # planning-quantile z for the cumulative (sqrt) safety buffer
