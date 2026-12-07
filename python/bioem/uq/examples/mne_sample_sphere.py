"""Notebook-free single-dipole EEG example on the cached MNE sample.

The log-skull uncertainty is illustrative, not a measured subject calibration.
No download, no plots, no files written. Requires an existing MNE installation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mne
import numpy as np

from bioem.uq import from_forward


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, required=True,
                        help='Absolute path of an already cached MNE-sample-data directory')
    args = parser.parse_args()
    sample = args.sample.resolve()
    data = sample/'MEG/sample/sample_audvis-ave.fif'
    cov_file = sample/'MEG/sample/sample_audvis-cov.fif'
    if not data.is_file() or not cov_file.is_file():
        parser.error('Cached sample evoked and covariance files are required; nothing was downloaded')
    mne.set_log_level('ERROR')
    evoked = mne.read_evokeds(data, condition=0, baseline=(None, 0), proj=False)
    evoked.pick('eeg', exclude='bads')
    evoked.set_eeg_reference('average', projection=True).apply_proj()
    covariance = mne.read_cov(cov_file)
    # The sample covariance describes trials; the evoked mean has 1/nave variance.
    covariance['data'] = covariance['data']/evoked.nave
    skull, log_skull_sd, skull_step, position_step = .008, .15, .0002, .00002
    sphere = mne.make_sphere_model(r0='auto', head_radius='auto', info=evoked.info,
        relative_radii=(.87, .89, .94, 1.), sigmas=(.3, 1.5, skull, .3))
    single = evoked.copy().crop(.08, .08)
    fitted, _ = mne.fit_dipole(single, covariance, sphere, min_dist=5.)
    position = fitted.pos[0]
    moment = fitted.amplitude[0]*fitted.ori[0]
    whitener, names, rank = mne.cov.compute_whitener(
        covariance, evoked.info, pca=True, return_rank=True)
    evoked.reorder_channels(names)

    def forward(p: np.ndarray, conductivity: float = skull) -> mne.Forward:
        model = mne.make_sphere_model(r0=sphere['r0'], head_radius=sphere['layers'][-1]['rad'],
            relative_radii=(.87, .89, .94, 1.), sigmas=(.3, 1.5, conductivity, .3))
        source = mne.setup_volume_source_space(pos=dict(rr=p[None], nn=np.array([[0., 0., 1.]])),
                                                add_interpolator=False)
        return mne.make_forward_solution(evoked.info, trans=None, src=source,
                                        bem=model, meg=False, eeg=True)

    baseline = forward(position)
    dk = (forward(position, skull*np.exp(skull_step))['sol']['data']-
          forward(position, skull*np.exp(-skull_step))['sol']['data'])/(2*skull_step)
    columns = np.column_stack([
        (forward(position+h)['sol']['data']-forward(position-h)['sol']['data']) @ moment/(2*position_step)
        for h in np.eye(3)*position_step])
    regions = from_forward(baseline, position, moment, dk, log_skull_sd**2,
                           position_jacobian=columns, whitener=whitener)
    print(json.dumps(dict(
        note='Illustrative workflow example; skull uncertainty assumed, not subject-calibrated',
        model='four-shell sphere', time_s=float(single.times[0]),
        skull_S_per_m=skull, assumed_log_skull_sd=log_skull_sd,
        retained_noise_rank=int(rank), goodness_of_fit_percent=float(fitted.gof[0]),
        fitted_position_m=position.tolist(),
        plugin_radii_mm=(regions.plugin.radii*1000).tolist(),
        delta_radii_mm=(regions.delta.radii*1000).tolist(),
        plugin_volume_mm3=regions.plugin.volume*1e9,
        delta_volume_mm3=regions.delta.volume*1e9,
    ), indent=2))


if __name__ == '__main__':
    main()
