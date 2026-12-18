"""
Stacked, shared time axis examples
----------------------------------
Figure 1: stacked panels, top panel keeps a normal title above the axes,
          lower panels get small labels inside the axes.
Figure 2: stacked panels, every panel gets a small label inside the axes
          and one title describes the whole figure.
"""

import matplotlib.pyplot as plt

import act

met = act.io.read_arm_netcdf(act.tests.EXAMPLE_MET1)
ceil = act.io.read_arm_netcdf(act.tests.EXAMPLE_CEIL1)

# ------------------------------------------------------------------
# Figure 1: shared x axis + stacked (default stacked_titles='inside')
# ------------------------------------------------------------------
display1 = act.plotting.TimeSeriesDisplay(
    {'met': met, 'ceil': ceil},
    subplot_shape=(3,),
    figsize=(10, 9),
    sharex=True,
    stacked=True,
    stacked_titles='inside',
)

# Top row keeps a normal title above the axes.
display1.plot(
    'backscatter',
    dsname='ceil',
    subplot_index=(0,),
    cmap='turbo',
    set_title='SGP Ceilometer and MET, 2019-01-01',
)
# Lower rows are drawn inside the axes (upper left).
display1.plot('temp_mean', dsname='met', subplot_index=(1,), set_title='Temperature')
display1.plot('rh_mean', dsname='met', subplot_index=(2,), set_title='Relative Humidity')

# ------------------------------------------------------------------
# Figure 2: shared x axis + stacked + all titles inside + figure title
# ------------------------------------------------------------------
display2 = act.plotting.TimeSeriesDisplay(
    {'met': met, 'ceil': ceil},
    subplot_shape=(3,),
    figsize=(10, 9),
    sharex=True,
    stacked=True,
)

display2.plot(
    'backscatter',
    dsname='ceil',
    subplot_index=(0,),
    cmap='turbo',
    set_title='SGP Ceilometer and MET, 2019-01-01',
)
display2.plot('temp_mean', dsname='met', subplot_index=(1,), set_title='Temperature')
display2.plot('rh_mean', dsname='met', subplot_index=(2,), set_title='Relative Humidity')

# Optional: second time axis in local time under the UTC axis.
# Adjust the bottom margin afterward and re-apply the stacking.
display2.add_timezone_axis('America/Chicago')
display2.fig.subplots_adjust(bottom=0.12)

plt.show()
