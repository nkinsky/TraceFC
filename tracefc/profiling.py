"""Use for profiling bottlenecks in code,
Copy and run in console, being sure to keep statement at beginning and end intact
"""

# Profiling initilization code
import cProfile, pstats, io
from pstats import SortKey
pr = cProfile.Profile()
pr.enable()

# Code to profile here
import sys
sys.path.append('/data/GitHub/TraceFC/')
sys.path.append('/data/GitHub/NeuroPy/')

import numpy as np
import tracefc.io.session_directory as sd
from tracefc.io.traceio import load_trace_events
from neuropy.io.minianio import MinianIO
from neuropy.core.ca_neurons import CaNeuronReg, PairwiseMap, MultiSessionMap, CaNeurons, load_pairwise_map
from tracefc.imaging.rasters import create_peth_and_raster_axes, plot_paired_CS_PETH
import itertools

# Specify sessions to plot here
animal = 'Finn'  # 'Jyn' # 'Rat698' # 'Rose' # 'Rey'
sessions = ['Habituation1', 'Habituation2']
keep = [['good', 'maybe_interneurons']] * len(sessions)
trim = [None] * len(sessions)

if animal == 'Finn':
    if "Training" in sessions:
        try:
            train_ind = np.where([sesh == "Training" for sesh in sessions])[0][0]
            keep[train_ind] = None
            trim[train_ind] = 'bad_units'
        except IndexError:
            pass

# Assemble data
careg = CaNeuronReg([MinianIO(basedir=sd.get_session_dir(animal, session)).trim_neurons(keep=ke, trim=tr)
                     for session, ke, tr in zip(sessions, keep, trim)], alias=sessions)

# Assemble maps
msm = MultiSessionMap(pwmaps=[careg.load_pairwise_map(sesh1, sesh2) for sesh1, sesh2 in
                              itertools.combinations(sessions, 2)], sesh_order=sessions)

# Get full map for all sessions
multi_sesh_map = msm.stepwise_reg(overwrite_indirect=True)

# First get coactive neurons
coactive_bool = (multi_sesh_map > -1).sum(axis=1) >= 2
coactive_map = multi_sesh_map[coactive_bool]
ncoactive = coactive_map.shape[0]

# Session params
animal = 'Finn'
cs_type= "CS-"
sessions = ['Habituation1', 'Habituation2']
# ['Habituation1', 'Recall1', 'Recall2']

sessions_dict = {"Habituation1": {"type": ["tone_habituation"], "cs_type": ["CS-"]},
                 "Habituation2": {"type": ["tone_habituation"], "cs_type": ["CS-"]},
                 "Training": {"type": ["training"], "cs_type": ["CS+"]},
                 "Recall1": {"type": ["tone_recall", "control_tone_recall"], "cs_type": ["CS+", "CS-"]},
                 "Recall2": {"type": ["tone_recall", "control_tone_recall", "control_tone_recall_novel1"],
                             "cs_type": ["CS+", "CS-", "CS-"]},
                 "Recall7": {"type": ["tone_recall", "control_tone_recall"], "cs_type": ["CS+", "CS-"]}
                 }
color_dict = {"CS+": {"color": "orange", "rgba": [1, 0.647, 0, 0.3]},
              "CS-": {"color": "green", "rgba": [0, 1, 0, 0.3]},
              }

cs_types = []
session_types = []
sessions_use = []
for session in sessions:
    sesh_dict = sessions_dict[session]
    sessions_use.extend([session] * len(sesh_dict["cs_type"]))
    cs_types.extend(sesh_dict["cs_type"])
    session_types.extend(sesh_dict["type"])
colors = [color_dict[cs_type]["rgba"] for cs_type in cs_types]

events = [load_trace_events(sd.get_session_dir(animal, session), sesh_type, cs_type)
          for session, sesh_type, cs_type in zip(sessions_use, session_types, cs_types)]
map_use = coactive_map[sessions_use]
caneurons_use = [careg.get_session(sesh) for sesh in sessions_use]

plot_paired_CS_PETH(caneurons_use, event_starts=[event[0] for event in events],
                    event_ends=[event[1] for event in events], var_plot='C',
                    neuron_inds=map_use.values.T, cs_types=cs_types, sesh_names=session_types,
                    cs_color=colors, plot_rast=True, cbar=False, cmap='viridis',
                    rasterized=True)

# Profile code below
pr.disable()
s = io.StringIO()
sortby = SortKey.CUMULATIVE
ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
ps.print_stats()
print(s.getvalue())