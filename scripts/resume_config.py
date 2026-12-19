"""Config that resumes a run from its last checkpoint; prints its path.

    python scripts/resume_config.py config.yaml

Unlike `torchannel-run --continue`, which starts sampling at once, statistics.t_stats is
kept: for a job that was interrupted, not for one that is being extended. Without a
checkpoint it prints the original config.
"""
import os
import sys

import yaml

with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)
folder = cfg['output']['results_folder']
field = os.path.join(folder, 'fields.npz')
if not os.path.exists(field):
    print(sys.argv[1])
    sys.exit()
cfg['initialization'] = {'type': 'parabolic', 'field_file': field, 'reset_time': False}
cfg.get('canopy', {}).get('forcing', {})['ramp_steps'] = 0
state = os.path.join(folder, cfg.get('statistics', {}).get('state_file', 'turbulence_stats_state.npz'))
if os.path.exists(state):
    cfg['statistics']['restart_state_file'] = state
path = os.path.join(folder, 'config_resume.yaml')
with open(path, 'w') as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(path)
