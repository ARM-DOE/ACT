"""
Shared time axis across subplots
--------------------------------

This example shows how to link the time axes of several subplots so that
zooming or panning one of them moves the others. It combines 1D
meteorological data and 2D ceilometer data from different datastreams.
"""

import matplotlib.pyplot as plt

import act

# Read in two datastreams covering the same day
met = act.io.read_arm_netcdf(act.tests.EXAMPLE_MET1)
ceil = act.io.read_arm_netcdf(act.tests.EXAMPLE_CEIL1)

# Create a display with three stacked subplots and a shared x (time) axis.
# sharex is passed through to matplotlib, so 'all', 'col' and 'row' also work.
display = act.plotting.TimeSeriesDisplay(
    {'met': met, 'ceil': ceil},
    subplot_shape=(3,),
    figsize=(10, 9),
    sharex=True,
)

display.plot('backscatter', dsname='ceil', subplot_index=(0,), cmap='turbo')
display.plot('temp_mean', dsname='met', subplot_index=(1,))
display.plot('rh_mean', dsname='met', subplot_index=(2,))

# Only the bottom subplot shows tick labels and the 'Time [UTC]' label.
# Because the axes are linked, setting the range on one subplot applies
# to all of them.
display.set_xrng(
    [
        met['time'].values[0] + (met['time'].values[-1] - met['time'].values[0]) // 4,
        met['time'].values[0] + (met['time'].values[-1] - met['time'].values[0]) // 2,
    ],
    subplot_index=(1,),
)

plt.show()
